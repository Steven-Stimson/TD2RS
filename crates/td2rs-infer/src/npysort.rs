//! NumPy 1.26.4-compatible indirect sorting for PSAURON batch construction.
//!
//! On AVX512_SKX x86_64, NumPy 1.26.4 dispatches int64 argsort to the pinned
//! x86-simd-sort implementation. Other targets use NumPy's generic indirect
//! quicksort with its heapsort depth fallback. No Python runtime is involved.

#[cfg(target_arch = "x86_64")]
extern "C" {
    fn td2rs_np1264_argsort_i64_avx512(values: *mut i64, indices: *mut i64, n: i64) -> i32;
}

#[cfg(target_arch = "x86_64")]
fn avx512_skx_available() -> bool {
    // These std macros include the required OS state/XGETBV checks.
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512cd")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512dq")
}

fn generic_aheapsort(values: &[i64], indices: &mut [i64]) {
    let n = indices.len();
    for l in (1..=(n / 2)).rev() {
        let tmp = indices[l - 1];
        let mut i = l;
        let mut j = l * 2;
        while j <= n {
            if j < n && values[indices[j - 1] as usize] < values[indices[j] as usize] {
                j += 1;
            }
            if values[tmp as usize] < values[indices[j - 1] as usize] {
                indices[i - 1] = indices[j - 1];
                i = j;
                j *= 2;
            } else {
                break;
            }
        }
        indices[i - 1] = tmp;
    }
    let mut end = n;
    while end > 1 {
        let tmp = indices[end - 1];
        indices[end - 1] = indices[0];
        end -= 1;
        let mut i = 1;
        let mut j = 2;
        while j <= end {
            if j < end && values[indices[j - 1] as usize] < values[indices[j] as usize] {
                j += 1;
            }
            if values[tmp as usize] < values[indices[j - 1] as usize] {
                indices[i - 1] = indices[j - 1];
                i = j;
                j *= 2;
            } else {
                break;
            }
        }
        indices[i - 1] = tmp;
    }
}

fn generic_aquicksort(values: &[i64], indices: &mut [i64]) {
    let num = indices.len();
    if num < 2 {
        return;
    }
    let mut pl = 0isize;
    let mut pr = num as isize - 1;
    let mut stack: Vec<(isize, isize, i32)> = Vec::new();
    let mut cdepth = ((usize::BITS - num.leading_zeros() - 1) * 2) as i32;
    loop {
        if cdepth < 0 {
            generic_aheapsort(values, &mut indices[pl as usize..=pr as usize]);
        } else {
            while pr - pl > 15 {
                let pm = pl + ((pr - pl) >> 1);
                if values[indices[pm as usize] as usize] < values[indices[pl as usize] as usize] {
                    indices.swap(pm as usize, pl as usize);
                }
                if values[indices[pr as usize] as usize] < values[indices[pm as usize] as usize] {
                    indices.swap(pr as usize, pm as usize);
                }
                if values[indices[pm as usize] as usize] < values[indices[pl as usize] as usize] {
                    indices.swap(pm as usize, pl as usize);
                }
                let pivot = values[indices[pm as usize] as usize];
                let mut pi = pl;
                let mut pj = pr - 1;
                indices.swap(pm as usize, pj as usize);
                loop {
                    pi += 1;
                    while values[indices[pi as usize] as usize] < pivot {
                        pi += 1;
                    }
                    pj -= 1;
                    while pivot < values[indices[pj as usize] as usize] {
                        pj -= 1;
                    }
                    if pi >= pj {
                        break;
                    }
                    indices.swap(pi as usize, pj as usize);
                }
                indices.swap(pi as usize, (pr - 1) as usize);
                cdepth -= 1;
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, cdepth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, cdepth));
                    pl = pi + 1;
                }
            }
            for pi in (pl + 1)..=pr {
                let vi = indices[pi as usize];
                let vp = values[vi as usize];
                let mut pj = pi;
                while pj > pl && vp < values[indices[pj as usize - 1] as usize] {
                    indices[pj as usize] = indices[pj as usize - 1];
                    pj -= 1;
                }
                indices[pj as usize] = vi;
            }
        }
        let Some((new_pl, new_pr, new_depth)) = stack.pop() else {
            break;
        };
        pl = new_pl;
        pr = new_pr;
        cdepth = new_depth;
    }
}

pub fn numpy_argsort_lengths(lengths: &[usize]) -> Result<Vec<usize>, String> {
    let mut values: Vec<i64> = lengths
        .iter()
        .map(|n| i64::try_from(*n).map_err(|_| "sequence length exceeds int64".to_string()))
        .collect::<Result<_, _>>()?;
    let mut indices: Vec<i64> = (0..lengths.len() as i64).collect();
    #[cfg(target_arch = "x86_64")]
    if avx512_skx_available() {
        // SAFETY: both vectors are contiguous, mutable, valid for n elements,
        // non-overlapping, and n fits i64. The wrapper initializes indices and
        // catches all C++ exceptions. Full AVX512_SKX + OS support was checked.
        let rc = unsafe {
            td2rs_np1264_argsort_i64_avx512(
                values.as_mut_ptr(),
                indices.as_mut_ptr(),
                lengths.len() as i64,
            )
        };
        if rc != 0 {
            return Err(format!("x86-simd-sort argsort failed with code {rc}"));
        }
    } else {
        generic_aquicksort(&values, &mut indices);
    }
    #[cfg(not(target_arch = "x86_64"))]
    generic_aquicksort(&values, &mut indices);
    indices
        .into_iter()
        .map(|i| usize::try_from(i).map_err(|_| "negative argsort index".to_string()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_sorted_permutation(values: &[i64], indices: &[i64]) {
        assert_eq!(indices.len(), values.len());
        let mut seen = indices.to_vec();
        seen.sort_unstable();
        assert_eq!(seen, (0..values.len() as i64).collect::<Vec<_>>());
        for pair in indices.windows(2) {
            assert!(values[pair[0] as usize] <= values[pair[1] as usize]);
        }
    }

    #[test]
    fn generic_fallback_is_sorted_permutation() {
        let values = [3, 1, 1, 2, 3, 0, 2, 1, 9, 9, 4, 5, 6, 0, 2, 1, 8];
        let mut indices: Vec<i64> = (0..values.len() as i64).collect();
        generic_aquicksort(&values, &mut indices);
        assert_valid_sorted_permutation(&values, &indices);
    }

    #[test]
    fn public_argsort_is_sorted_permutation() {
        let lengths = [3, 1, 1, 2, 3, 0, 2, 1, 9, 9, 4, 5, 6, 0, 2, 1, 8];
        let values: Vec<i64> = lengths.iter().map(|x| *x as i64).collect();
        let indices = numpy_argsort_lengths(&lengths).unwrap();
        let indices_i64: Vec<i64> = indices.into_iter().map(|x| x as i64).collect();
        assert_valid_sorted_permutation(&values, &indices_i64);
    }
}

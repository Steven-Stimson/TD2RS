use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn alias(applet: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "td2rs_command_alias_{}_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed),
        applet.replace('.', "_")
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(applet);
    let binary = env!("CARGO_BIN_EXE_td2rs-cli");
    std::fs::hard_link(binary, &path)
        .or_else(|_| std::fs::copy(binary, &path).map(|_| ()))
        .unwrap();
    path
}

#[test]
fn original_td2_stage_entry_points_show_their_stage_help() {
    for (applet, expected) in [
        ("TD2.LongOrfs", "Find long ORFs in transcripts"),
        ("TD2.Predict", "Predict coding regions"),
    ] {
        let alias = alias(applet);
        let output = Command::new(&alias).output().unwrap();
        assert!(
            output.status.success(),
            "{applet} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains(expected), "{applet} help was {stdout}");
        std::fs::remove_dir_all(alias.parent().unwrap()).unwrap();
    }
}

#[test]
fn original_td2_root_entry_point_lists_original_aliases() {
    let alias = alias("TD2");
    let output = Command::new(&alias).output().unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("TD2.LongOrfs / TD2.Predict"));
    std::fs::remove_dir_all(alias.parent().unwrap()).unwrap();
}

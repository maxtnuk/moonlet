//! One device alone, with what it received in a recorded run.

mod common;

use common::*;
use std::path::Path;

fn said(args: &[&str]) -> (i32, String) {
    let (code, out, err) = moonlet(args);
    (code, out + &err)
}

fn replay(dir: &Path, device: usize) -> (i32, String) {
    let path = |f: &str| s(&dir.join(f)).to_string();
    said(&["run", &path("parts"), "--inputs", &path("inputs"), "--results", &path("alone"), "--device", &device.to_string(), "--replay", &path("recording")])
}

#[test]
fn every_device_alone_gives_the_same_bits() {
    for name in ["hidden-chip", "ffn-chip4-node", "hidden-ffn-rack3", "stage-2", "split-result", "pipeline", "there-and-back"] {
        let (dir, text) = (folder(&format!("alone-{name}")), system(name));
        let (inputs, _) = inputs(&dir, &text, 5);
        let parts = split(&dir, &text);
        let (results, recording) = (dir.join("out"), dir.join("recording"));
        let (code, out) = said(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&results), "--record", s(&recording)]);
        assert_eq!(code, 0, "{name}: {out}");
        let devices = std::fs::read_dir(&recording).unwrap().count();
        let mut compared = 0;
        for device in 0..devices {
            let (code, out) = replay(&dir, device);
            assert_eq!(code, 0, "{name}: {out}");
            let files: Vec<_> = std::fs::read_dir(&results).unwrap().map(|e| e.unwrap().path()).filter(|p| s(p).ends_with(&format!(".device{device}.npy"))).collect();
            let Some(joint) = files.first() else {
                assert!(out.contains(&format!("device {device} returns nothing")), "{out}");
                continue;
            };
            assert!(std::fs::read(joint).unwrap() == std::fs::read(dir.join("alone").join(joint.file_name().unwrap())).unwrap(), "{name}: device {device}");
            compared += 1;
        }
        assert_eq!(compared, if PIPELINES.contains(&name) { 1 } else { devices }, "{name}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_recording_must_fit() {
    let (dir, text) = (folder("alone-wrong"), system("hidden-chip"));
    let (inputs, _) = inputs(&dir, &text, 5);
    let parts = split(&dir, &text);
    let args = |out: &str, recording: &str| said(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&dir.join(out)), "--record", s(&dir.join(recording))]);
    assert_eq!(args("out", "recording").0, 0);
    let (code, out) = args("out2", "recording");
    assert!(code == 2 && out.contains("recording already exists") && !dir.join("out2").exists(), "{out}");

    // what the device received decides the result, so the recording is really used
    let received = dir.join("recording/device1/nvswitch.ar1.npy");
    let good = std::fs::read(&received).unwrap();
    let mut other = good.clone();
    *other.last_mut().unwrap() ^= 1;
    std::fs::write(&received, &other).unwrap();
    assert_eq!(replay(&dir, 1).0, 0);
    assert_eq!(std::fs::read(dir.join("alone/y.device1.npy")).unwrap(), other);
    std::fs::remove_dir_all(dir.join("alone")).unwrap();

    std::fs::remove_file(&received).unwrap();
    let (code, out) = replay(&dir, 1);
    assert!(code == 1 && out.contains("device 1: nvswitch:ar1: ") && out.contains("nvswitch.ar1.npy: No such file"), "{out}");
    let head = dir.join("recording/device1/recording.txt");
    let text = std::fs::read_to_string(&head).unwrap();
    std::fs::write(&head, text.replace("fnv1a64:", "fnv1a64:9")).unwrap();
    let (code, out) = replay(&dir, 1);
    assert!(code == 1 && out.contains("is not a recording of device 1 of the plan `fnv1a64:"), "{out}");
    std::fs::remove_file(&head).unwrap();
    let (code, out) = replay(&dir, 1);
    assert!(code == 1 && out.contains("no complete recording of device 1"), "{out}");
    let (alone, of_program) = (dir.join("alone"), concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/followed/right"));
    let (code, out) = said(&["run", s(&parts), "--inputs", s(&inputs), "--results", s(&alone), "--device", "1", "--replay", of_program]);
    assert!(code == 1 && out.contains("followed/right is a recording of a PyTorch program, and not of `moonlet run`\n  help: compare it with the plan: `moonlet follow <plan> "), "{out}");
    assert!(!dir.join("alone").exists());
}

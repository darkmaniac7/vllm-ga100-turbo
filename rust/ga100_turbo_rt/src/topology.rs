use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct DeviceTopo {
    pub bdf: String,
    pub numa_node: i32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub root_bridge_hash: u64,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn parse_hex_file(path: &Path) -> u32 {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
        .unwrap_or(0)
}

/// Normalize CUDA PCI bus ID (e.g. "00000000:C1:00.0") to sysfs format ("0000:c1:00.0").
pub fn normalize_bdf(raw: &str) -> String {
    let s = raw.trim().to_ascii_lowercase();
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() == 3 {
        let dom = parts[0];
        let dom4 = if dom.len() > 4 { &dom[dom.len() - 4..] } else { dom };
        format!("{:0>4}:{:0>2}:{}", dom4, parts[1], parts[2])
    } else {
        s
    }
}

/// Inspect sysfs for NUMA node, PCI device ID (e.g. 0x20b5 A100 vs 0x20c2 CMP 170HX),
/// and the immediate PCIe root complex / switch upstream bridge (for PHB detection).
pub fn probe_pci_topology(raw_bdf: &str) -> DeviceTopo {
    let bdf = normalize_bdf(raw_bdf);
    let dev_dir = format!("/sys/bus/pci/devices/{}", bdf);
    let dev_path = Path::new(&dev_dir);

    let numa_node = fs::read_to_string(dev_path.join("numa_node"))
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0)
        .max(0);

    let vendor_id = parse_hex_file(&dev_path.join("vendor"));
    let device_id = parse_hex_file(&dev_path.join("device"));

    // Resolve canonical sysfs path, e.g.
    // /sys/devices/pci0000:c0/0000:c0:01.1/0000:c1:00.0 -> root bridge "pci0000:c0"
    // Two GPUs under the exact same "pci0000:XX" root bus share a PHB root complex!
    let root_key = fs::canonicalize(dev_path)
        .ok()
        .and_then(|p| {
            let s = p.to_string_lossy().into_owned();
            for comp in s.split('/') {
                if comp.starts_with("pci") && comp.contains(':') {
                    return Some(comp.to_string());
                }
            }
            None
        })
        .unwrap_or_else(|| format!("unknown:{}", bdf));

    DeviceTopo {
        bdf,
        numa_node,
        vendor_id,
        device_id,
        root_bridge_hash: fnv1a_64(root_key.as_bytes()),
    }
}

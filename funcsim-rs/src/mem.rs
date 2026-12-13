//! Memory model: mirrors `functional_sim/src/misc/memory.py`.
//!
//! Python keeps two dicts keyed by integer address. Data keys are whatever
//! address was written (the `.in` files use 2-byte spacing, so keys overlap),
//! and the dump lists exactly the keys that exist. To keep that behaviour and
//! still be fast, even non-negative addresses live in a dense table indexed by
//! `addr >> 1` with a presence bitmap; everything else goes to a hash map.

use std::collections::HashMap;
use std::fmt::Write as _;

/// Dense table covers addresses below this (2 GiB of address space).
const DENSE_LIMIT: i64 = 1 << 31;

#[derive(Default)]
pub struct Memory {
    /// Instruction memory: address -> 40 upper-case hex digits (160 bits).
    pub instr: Vec<(i64, String)>,
    dense: Vec<u32>,
    present: Vec<u64>,
    sparse: HashMap<i64, u32>,
}

impl Memory {
    pub fn load(path: &str) -> Result<Memory, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut mem = Memory::default();
        let mut instr: HashMap<i64, String> = HashMap::new();
        let mut data_mode = false;
        for (n, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with(".data") {
                data_mode = true;
                continue;
            }
            let parts: Vec<&str> = line.split(':').collect();
            if parts.len() != 2 {
                return Err(format!("Invalid format at line {}: '{}'", n + 1, line));
            }
            let bad = || format!("Invalid hex at line {}: '{}'", n + 1, line);
            let addr = i64::from_str_radix(parts[0].trim(), 16).map_err(|_| bad())?;
            let digits: String = parts[1].chars().filter(|c| *c != ' ' && *c != '_').collect();
            let digits = digits.trim();
            if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(bad());
            }
            let sig = digits.trim_start_matches('0');
            if data_mode {
                if sig.len() > 8 {
                    return Err(format!("Data value too large at line {}", n + 1));
                }
                let v = u32::from_str_radix(if sig.is_empty() { "0" } else { sig }, 16).map_err(|_| bad())?;
                mem.write_data(addr, v);
            } else {
                if sig.len() > 40 {
                    return Err(format!("Instruction too large at line {}", n + 1));
                }
                instr.insert(addr, format!("{:0>40}", sig.to_ascii_uppercase()));
            }
        }
        mem.instr = instr.into_iter().collect();
        mem.instr.sort();
        Ok(mem)
    }

    #[inline]
    fn dense_index(addr: i64) -> Option<usize> {
        if addr >= 0 && addr < DENSE_LIMIT && addr & 1 == 0 {
            Some((addr >> 1) as usize)
        } else {
            None
        }
    }

    /// `data_mem.get(addr)`.
    #[inline]
    pub fn get(&self, addr: i64) -> Option<u32> {
        match Self::dense_index(addr) {
            Some(i) => {
                if i < self.dense.len() && (self.present[i >> 6] >> (i & 63)) & 1 == 1 {
                    Some(self.dense[i])
                } else {
                    None
                }
            }
            None => self.sparse.get(&addr).copied(),
        }
    }

    /// `read_data`: missing keys read as 0.
    #[inline]
    pub fn read_data(&self, addr: i64) -> u32 {
        self.get(addr).unwrap_or(0)
    }

    #[inline]
    pub fn write_data(&mut self, addr: i64, v: u32) {
        match Self::dense_index(addr) {
            Some(i) => {
                if i >= self.dense.len() {
                    let n = (i + 1).next_power_of_two().max(1 << 16);
                    self.dense.resize(n, 0);
                    self.present.resize((n + 63) / 64, 0);
                }
                self.dense[i] = v;
                self.present[i >> 6] |= 1u64 << (i & 63);
            }
            None => {
                self.sparse.insert(addr, v);
            }
        }
    }

    /// BF16 halfword at a byte address, little-endian inside the 32-bit word
    /// that covers it; falls back to a lone entry at the exact address.
    #[inline]
    pub fn read_bf16_le(&self, byte_addr: u32) -> u16 {
        let ba = byte_addr as i64;
        let wa = ba & !3;
        if let Some(w) = self.get(wa) {
            return if ba & 2 != 0 { (w >> 16) as u16 } else { w as u16 };
        }
        match self.get(ba) {
            Some(l) => l as u16,
            None => 0,
        }
    }

    #[inline]
    pub fn write_bf16_le(&mut self, byte_addr: u32, h: u16) {
        let ba = byte_addr as i64;
        let wa = ba & !3;
        let w = self.read_data(wa);
        let w = if ba & 2 != 0 {
            (w & 0xFFFF) | ((h as u32) << 16)
        } else {
            (w & 0xFFFF_0000) | h as u32
        };
        self.write_data(wa, w);
    }

    pub fn max_data_addr(&self) -> Option<i64> {
        self.data_entries().last().map(|e| e.0)
    }

    fn data_entries(&self) -> Vec<(i64, u32)> {
        let mut out: Vec<(i64, u32)> = Vec::new();
        for (wi, word) in self.present.iter().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let i = wi * 64 + b;
                out.push(((i as i64) << 1, self.dense[i]));
            }
        }
        out.extend(self.sparse.iter().map(|(a, v)| (*a, *v)));
        out.sort();
        out
    }

    /// Same text as `Memory.dump_to_file`.
    pub fn dump(&self) -> String {
        let mut s = String::new();
        for (addr, hex) in &self.instr {
            let _ = writeln!(s, "{}: {}", py_hex8(*addr), hex);
        }
        s.push_str("\nDATA MEM\n");
        for (addr, v) in self.data_entries() {
            let _ = writeln!(s, "{}: {:08X}", py_hex8(addr), v);
        }
        s
    }
}

/// Python `f"{addr:08X}"` (sign-aware, zero padded to width 8).
fn py_hex8(a: i64) -> String {
    if a < 0 {
        format!("-{:07X}", -a)
    } else {
        format!("{:08X}", a)
    }
}

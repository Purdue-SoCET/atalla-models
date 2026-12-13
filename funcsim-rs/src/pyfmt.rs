//! Float formatting that reproduces Python's `repr(float)` and NumPy's
//! `repr(np.float32)`, so dumps are byte-identical to the Python simulator.

/// Shortest decimal digits that round-trip, and the base-10 exponent, of a
/// positive finite non-zero value. Among equally short candidates Python and
/// NumPy print the one nearest the exact value (ties to even), which is what
/// fixed-precision formatting gives; Rust's own shortest form can differ in
/// the last digit, so search precisions instead of using `{:e}`.
fn split(e_form: &str) -> (String, i32) {
    let (mant, exp) = e_form.split_once('e').unwrap();
    (mant.replace('.', ""), exp.parse().unwrap())
}

fn digits_exp_f64(x: f64) -> (String, i32) {
    // Shortest form first; then, at that length, prefer the correctly rounded
    // digits when they also round-trip (this is where the tie rule matters).
    let shortest = format!("{:e}", x);
    let p = split(&shortest).0.len() - 1;
    let fixed = format!("{:.*e}", p, x);
    split(if fixed.parse::<f64>() == Ok(x) { &fixed } else { &shortest })
}

fn digits_exp_f32(x: f32) -> (String, i32) {
    let shortest = format!("{:e}", x);
    let p = split(&shortest).0.len() - 1;
    let fixed = format!("{:.*e}", p, x);
    split(if fixed.parse::<f32>() == Ok(x) { &fixed } else { &shortest })
}

fn positional(d: &str, e: i32) -> String {
    if e >= 0 {
        let n = (e + 1) as usize;
        if d.len() <= n {
            format!("{}{}.0", d, "0".repeat(n - d.len()))
        } else {
            format!("{}.{}", &d[..n], &d[n..])
        }
    } else {
        format!("0.{}{}", "0".repeat((-e - 1) as usize), d)
    }
}

fn scientific(d: &str, e: i32) -> String {
    let mant = if d.len() > 1 { format!("{}.{}", &d[..1], &d[1..]) } else { d.to_string() };
    format!("{}e{}{:02}", mant, if e < 0 { '-' } else { '+' }, e.abs())
}

/// Python `repr(x)` for a float.
pub fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x.is_infinite() {
        return format!("{sign}inf");
    }
    if x == 0.0 {
        return format!("{sign}0.0");
    }
    let (d, e) = digits_exp_f64(x.abs());
    let body = if (-4..16).contains(&e) { positional(&d, e) } else { scientific(&d, e) };
    format!("{sign}{body}")
}

/// NumPy 2 `repr(np.float32(x))`, e.g. `np.float32(0.025390625)`.
pub fn np_float32(x: f32) -> String {
    let inner = if x.is_nan() {
        "nan".to_string()
    } else {
        let sign = if x.is_sign_negative() { "-" } else { "" };
        if x.is_infinite() {
            format!("{sign}inf")
        } else if x == 0.0 {
            format!("{sign}0.0")
        } else {
            let a = x.abs();
            let (d, e) = digits_exp_f32(a);
            let af = a as f64;
            // NumPy prints float32 positionally only in [1e-4, 1e6).
            let body = if af < 1e-4 || af >= 1e6 { scientific(&d, e) } else { positional(&d, e) };
            format!("{sign}{body}")
        }
    };
    format!("np.float32({inner})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_float_repr() {
        assert_eq!(py_float(8256.0), "8256.0");
        assert_eq!(py_float(2.26953125), "2.26953125");
        assert_eq!(py_float(32.78301886792453), "32.78301886792453");
        assert_eq!(py_float(0.0001), "0.0001");
        assert_eq!(py_float(0.00001), "1e-05");
        assert_eq!(py_float(1e16), "1e+16");
        assert_eq!(py_float(1.5e-7), "1.5e-07");
        assert_eq!(py_float(-0.5), "-0.5");
        assert_eq!(py_float(0.0), "0.0");
        assert_eq!(py_float(6.189700196426902e26), "6.189700196426902e+26");
        assert_eq!(py_float(-5.316911983139664e36), "-5.316911983139664e+36");
    }

    #[test]
    fn numpy_float32_repr() {
        assert_eq!(np_float32(0.025390625), "np.float32(0.025390625)");
        assert_eq!(np_float32(1.0), "np.float32(1.0)");
        assert_eq!(np_float32(-10000.0), "np.float32(-10000.0)");
        assert_eq!(np_float32(1e-5), "np.float32(1e-05)");
        assert_eq!(np_float32(-0.212890625), "np.float32(-0.21289062)");
        assert_eq!(np_float32(8716288.0), "np.float32(8.716288e+06)");
        assert_eq!(np_float32(999999.0), "np.float32(999999.0)");
    }
}

//! Stdin->stdout JSON CLI for cross-language Python-vs-Rust Center parity testing.

use std::io::{self, Read, Write};

fn main() {
    let mut input = String::new();
    if let Err(err) = io::stdin().read_to_string(&mut input) {
        eprintln!("failed to read stdin: {err}");
        std::process::exit(1);
    }
    match center::run_parity_json(&input) {
        Ok(output) => {
            if let Err(err) = io::stdout().write_all(output.as_bytes()) {
                eprintln!("failed to write stdout: {err}");
                std::process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("center_parity_cli error: {err}");
            std::process::exit(2);
        }
    }
}

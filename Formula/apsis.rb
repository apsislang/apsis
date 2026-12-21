class Apsis < Formula
  desc "Zero-LLVM sovereign systems, smart-contract & verified intelligence compiler"
  homepage "https://apsislang.org"
  license "Apache-2.0"
  version "0.4.0"
  head "https://github.com/apsislang/apsis.git", branch: "main"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/apsislang/apsis/releases/download/v0.4.0/apsis-macos-arm64.tar.gz"
      sha256 "4d43eadfd113f2cc1efaa72ff2e8ff2104c8bfbe27e8e1c56c8693531ed7d6ab"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/apsislang/apsis/releases/download/v0.4.0/apsis-linux-arm64.tar.gz"
      sha256 "92f08dc46d7feb8fcb826bb8f05ac715c1aafb8ef70d45f5ae26e8498d4ea63a"
    else
      url "https://github.com/apsislang/apsis/releases/download/v0.4.0/apsis-linux-x86_64.tar.gz"
      sha256 "b8d3a753cb5897c9b748110473fb4f6f73a4c83acabaacd2fe37891af7ff677c"
    end
  end

  def install
    if build.head?
      system "cargo", "install", *std_cargo_args(path: "crates/apsis-cli")
      system "cargo", "install", *std_cargo_args(path: "crates/apsis-rt")
    else
      bin.install "apsis"
      bin.install "apsisd" if File.exist?("apsisd")
    end
  end

  test do
    (testpath/"hello.apsis").write <<~APSIS
      @total
      fn add_checked(a: i64 in 0..=100, b: i64 in 0..=100) -> i64
          ensures { result.now == a + b }
      {
          return a + b
      }

      fn main() -> i64 {
          return add_checked(20, 22)
      }
    APSIS
    system bin/"apsis", "check", testpath/"hello.apsis"
    assert_match "42", shell_output("#{bin}/apsis run #{testpath}/hello.apsis")
  end
end

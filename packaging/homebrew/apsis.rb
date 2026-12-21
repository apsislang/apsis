# Homebrew Formula for Apsis (https://apsislang.org)
# Tap usage: brew install apsislang/tap/apsis
class Apsis < Formula
  desc "Zero-GC, zero-LLVM systems & intelligence programming language"
  homepage "https://apsislang.org"
  version "0.4.0"
  license "Apache-2.0 WITH LLVM-exception"

  on_macos do
    on_arm do
      url "https://github.com/apsislang/apsis/releases/download/v#{version}/apsis-macos-arm64.tar.gz"
      # sha256 "<populated-from-SHA256SUMS.txt-on-release>"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/apsislang/apsis/releases/download/v#{version}/apsis-linux-x86_64.tar.gz"
      # sha256 "<populated-from-SHA256SUMS.txt-on-release>"
    end
    on_arm do
      url "https://github.com/apsislang/apsis/releases/download/v#{version}/apsis-linux-arm64.tar.gz"
      # sha256 "<populated-from-SHA256SUMS.txt-on-release>"
    end
  end

  def install
    bin.install "apsis"
    bin.install "apsisd" if File.exist?("apsisd")
  end

  test do
    assert_match "apsis", shell_output("#{bin}/apsis --help")
  end
end

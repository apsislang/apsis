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
      sha256 "4d43eadfd113f2cc1efaa72ff2e8ff2104c8bfbe27e8e1c56c8693531ed7d6ab"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/apsislang/apsis/releases/download/v#{version}/apsis-linux-x86_64.tar.gz"
      sha256 "b8d3a753cb5897c9b748110473fb4f6f73a4c83acabaacd2fe37891af7ff677c"
    end
    on_arm do
      url "https://github.com/apsislang/apsis/releases/download/v#{version}/apsis-linux-arm64.tar.gz"
      sha256 "92f08dc46d7feb8fcb826bb8f05ac715c1aafb8ef70d45f5ae26e8498d4ea63a"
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

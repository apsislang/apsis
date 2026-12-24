//! Single-byte EBCDIC conversions. Preserve every code point, including NEL,
//! in standalone conversions. Only source ingestion normalizes line endings.
use super::Result;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    #[default]
    Utf8,
    Ibm037,
    Ibm500,
    Ibm1047,
    Ibm1140,
    Ibm1148,
}

impl std::str::FromStr for Encoding {
    type Err = String;
    fn from_str(name: &str) -> Result<Self> {
        match name
            .to_ascii_lowercase()
            .replace('-', "")
            .trim_start_matches("ibm")
            .trim_start_matches("cp")
        {
            "utf8" => Ok(Self::Utf8),
            "037" | "37" => Ok(Self::Ibm037),
            "500" => Ok(Self::Ibm500),
            "1047" => Ok(Self::Ibm1047),
            "1140" => Ok(Self::Ibm1140),
            "1148" => Ok(Self::Ibm1148),
            _ => Err(format!(
                "unknown encoding {name}, use utf8, 037, 500, 1047, 1140 or 1148"
            )),
        }
    }
}

impl Encoding {
    fn table(self) -> [char; 256] {
        let mut t = IBM037.map(char::from);
        if matches!(self, Self::Ibm500 | Self::Ibm1148) {
            for (i, c) in [
                (74, '['),
                (79, '!'),
                (90, ']'),
                (95, '^'),
                (176, '¢'),
                (186, '¬'),
                (187, '|'),
            ] {
                t[i] = c;
            }
        }
        if self == Self::Ibm1047 {
            for (i, c) in [
                (95, '^'),
                (173, '['),
                (176, '¬'),
                (186, 'Ý'),
                (187, '¨'),
                (189, ']'),
            ] {
                t[i] = c;
            }
        }
        if matches!(self, Self::Ibm1140 | Self::Ibm1148) {
            t[159] = '€';
        }
        t
    }
    pub fn decode(self, bytes: &[u8]) -> Result<String> {
        if self == Self::Utf8 {
            return String::from_utf8(bytes.to_vec()).map_err(|e| e.to_string());
        }
        let table = self.table();
        Ok(bytes.iter().map(|b| table[*b as usize]).collect())
    }
    pub fn encode(self, text: &str) -> Result<Vec<u8>> {
        if self == Self::Utf8 {
            return Ok(text.as_bytes().to_vec());
        }
        let mut inverse = [None; 256];
        let mut euro = None;
        for (i, c) in self.table().into_iter().enumerate() {
            if c == '€' {
                euro = Some(i as u8)
            } else {
                inverse[c as usize] = Some(i as u8);
            }
        }
        text.char_indices()
            .map(|(i, c)| {
                let b = if c == '€' {
                    euro
                } else {
                    inverse.get(c as usize).copied().flatten()
                };
                b.ok_or_else(|| format!("{c:?} at UTF-8 byte {i} is not representable in {self:?}"))
            })
            .collect()
    }
    pub fn source(self, data: &[u8], lrecl: Option<usize>) -> Result<String> {
        if let Some(size) = lrecl {
            if size == 0 || !data.len().is_multiple_of(size) {
                return Err("invalid or partial fixed-length source record".into());
            }
            let mut s = String::new();
            for record in data.chunks_exact(size) {
                s.push_str(&self.decode(record)?);
                s.push('\n');
            }
            return Ok(s);
        }
        Ok(self.decode(data)?.replace('\u{85}', "\n"))
    }
}

// CCSID 37 to Unicode (Latin-1 subset). Other pages differ at the positions above.
const IBM037: [u8; 256] = [
    0, 1, 2, 3, 156, 9, 134, 127, 151, 141, 142, 11, 12, 13, 14, 15, 16, 17, 18, 19, 157, 133, 8,
    135, 24, 25, 146, 143, 28, 29, 30, 31, 128, 129, 130, 131, 132, 10, 23, 27, 136, 137, 138, 139,
    140, 5, 6, 7, 144, 145, 22, 147, 148, 149, 150, 4, 152, 153, 154, 155, 20, 21, 158, 26, 32,
    160, 226, 228, 224, 225, 227, 229, 231, 241, 162, 46, 60, 40, 43, 124, 38, 233, 234, 235, 232,
    237, 238, 239, 236, 223, 33, 36, 42, 41, 59, 172, 45, 47, 194, 196, 192, 193, 195, 197, 199,
    209, 166, 44, 37, 95, 62, 63, 248, 201, 202, 203, 200, 205, 206, 207, 204, 96, 58, 35, 64, 39,
    61, 34, 216, 97, 98, 99, 100, 101, 102, 103, 104, 105, 171, 187, 240, 253, 254, 177, 176, 106,
    107, 108, 109, 110, 111, 112, 113, 114, 170, 186, 230, 184, 198, 164, 181, 126, 115, 116, 117,
    118, 119, 120, 121, 122, 161, 191, 208, 221, 222, 174, 94, 163, 165, 183, 169, 167, 182, 188,
    189, 190, 91, 93, 175, 168, 180, 215, 123, 65, 66, 67, 68, 69, 70, 71, 72, 73, 173, 244, 246,
    242, 243, 245, 125, 74, 75, 76, 77, 78, 79, 80, 81, 82, 185, 251, 252, 249, 250, 255, 92, 247,
    83, 84, 85, 86, 87, 88, 89, 90, 178, 212, 214, 210, 211, 213, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 179, 219, 220, 217, 218, 159,
];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reversible_pages_and_fixed_records() {
        let bytes: Vec<_> = (0..=255).collect();
        for code in ["037", "IBM500", "cp1047", "1140", "1148"] {
            let page: Encoding = code.parse().unwrap();
            assert_eq!(page.encode(&page.decode(&bytes).unwrap()).unwrap(), bytes);
        }
        assert_eq!(
            Encoding::Ibm1148.encode("Zürich €").unwrap(),
            [233, 220, 153, 137, 131, 136, 64, 159]
        );
        assert!(Encoding::Ibm500.encode("€").is_err());
        assert_eq!(
            Encoding::Ibm037
                .source(&[193, 64, 194, 64], Some(2))
                .unwrap(),
            "A \nB \n"
        );
        assert!(Encoding::Ibm037.source(&[193], Some(2)).is_err());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: usize,
    pub col: usize,
}

impl Span {
    pub fn new(start: usize, end: usize, line: usize, col: usize) -> Self {
        Self {
            start,
            end,
            line,
            col,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub kind: &'static str,
    pub message: String,
    pub span: Span,
}

impl Diagnostic {
    pub fn error(kind: &'static str, message: impl Into<String>, span: Span) -> Self {
        Self {
            kind,
            message: message.into(),
            span,
        }
    }

    pub fn render(&self, filename: &str, source: &str) -> String {
        let mut out = format!(
            "error[{}]: {}\n  --> {}:{}:{}\n",
            self.kind,
            self.message,
            filename,
            self.span.line.max(1),
            self.span.col.max(1)
        );
        if self.span.line >= 1 {
            if let Some(line_str) = source.lines().nth(self.span.line - 1) {
                let line_num = self.span.line;
                out.push_str(&format!("   |\n{:>2} | {}\n", line_num, line_str));
                let caret_pad = " ".repeat(self.span.col.saturating_sub(1));
                let width = self.span.end.saturating_sub(self.span.start).clamp(1, 32);
                out.push_str(&format!("   | {}{}\n", caret_pad, "^".repeat(width)));
            }
        }
        out
    }
}

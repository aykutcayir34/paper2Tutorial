"""LaTeX sanitization, availability detection, and readable Unicode fallback helpers."""

from __future__ import annotations

import re
import shutil

_UNICODE_TO_LATEX: dict[str, str] = {
    "×": r"\times ",
    "÷": r"\div ",
    "·": r"\cdot ",
    "•": r"\cdot ",
    "→": r"\rightarrow ",
    "←": r"\leftarrow ",
    "↔": r"\leftrightarrow ",
    "⇒": r"\Rightarrow ",
    "⇐": r"\Leftarrow ",
    "⇔": r"\Leftrightarrow ",
    "≤": r"\leq ",
    "≥": r"\geq ",
    "≠": r"\neq ",
    "≈": r"\approx ",
    "≡": r"\equiv ",
    "∞": r"\infty ",
    "±": r"\pm ",
    "∓": r"\mp ",
    "∑": r"\sum ",
    "∏": r"\prod ",
    "∫": r"\int ",
    "√": r"\sqrt",
    "∂": r"\partial ",
    "∇": r"\nabla ",
    "∈": r"\in ",
    "∉": r"\notin ",
    "⊂": r"\subset ",
    "⊆": r"\subseteq ",
    "∪": r"\cup ",
    "∩": r"\cap ",
    "∀": r"\forall ",
    "∃": r"\exists ",
    "⊗": r"\otimes ",
    "⊕": r"\oplus ",
    "⊙": r"\odot ",
    "⊤": r"^{\top}",
    "‖": r"\|",
    "−": "-",
    "–": "-",
    "—": "-",
    "²": "^2",
    "³": "^3",
    "ᵀ": "^T",
    "α": r"\alpha ",
    "β": r"\beta ",
    "γ": r"\gamma ",
    "δ": r"\delta ",
    "ε": r"\epsilon ",
    "ϵ": r"\epsilon ",
    "ζ": r"\zeta ",
    "η": r"\eta ",
    "θ": r"\theta ",
    "ι": r"\iota ",
    "κ": r"\kappa ",
    "λ": r"\lambda ",
    "μ": r"\mu ",
    "ν": r"\nu ",
    "ξ": r"\xi ",
    "π": r"\pi ",
    "ρ": r"\rho ",
    "σ": r"\sigma ",
    "τ": r"\tau ",
    "υ": r"\upsilon ",
    "φ": r"\phi ",
    "ϕ": r"\phi ",
    "χ": r"\chi ",
    "ψ": r"\psi ",
    "ω": r"\omega ",
    "Γ": r"\Gamma ",
    "Δ": r"\Delta ",
    "Θ": r"\Theta ",
    "Λ": r"\Lambda ",
    "Ξ": r"\Xi ",
    "Π": r"\Pi ",
    "Σ": r"\Sigma ",
    "Φ": r"\Phi ",
    "Ψ": r"\Psi ",
    "Ω": r"\Omega ",
}

_LATEX_TO_UNICODE: list[tuple[str, str]] = [
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\leftrightarrow", "↔"),
    (r"\Rightarrow", "⇒"),
    (r"\Leftrightarrow", "⇔"),
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\div", "÷"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\ne", "≠"),
    (r"\approx", "≈"),
    (r"\equiv", "≡"),
    (r"\infty", "∞"),
    (r"\pm", "±"),
    (r"\sum", "∑"),
    (r"\prod", "∏"),
    (r"\int", "∫"),
    (r"\partial", "∂"),
    (r"\nabla", "∇"),
    (r"\notin", "∉"),
    (r"\in", "∈"),
    (r"\subseteq", "⊆"),
    (r"\subset", "⊂"),
    (r"\cup", "∪"),
    (r"\cap", "∩"),
    (r"\forall", "∀"),
    (r"\exists", "∃"),
    (r"\otimes", "⊗"),
    (r"\oplus", "⊕"),
    (r"\odot", "⊙"),
    (r"\top", "T"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\delta", "δ"),
    (r"\varepsilon", "ε"),
    (r"\epsilon", "ε"),
    (r"\zeta", "ζ"),
    (r"\eta", "η"),
    (r"\theta", "θ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\nu", "ν"),
    (r"\xi", "ξ"),
    (r"\pi", "π"),
    (r"\rho", "ρ"),
    (r"\sigma", "σ"),
    (r"\tau", "τ"),
    (r"\varphi", "φ"),
    (r"\phi", "φ"),
    (r"\chi", "χ"),
    (r"\psi", "ψ"),
    (r"\omega", "ω"),
    (r"\Delta", "Δ"),
    (r"\Sigma", "Σ"),
    (r"\Omega", "Ω"),
    (r"\Theta", "Θ"),
    (r"\Lambda", "Λ"),
    (r"\Phi", "Φ"),
    (r"\Psi", "Ψ"),
    (r"\Pi", "Π"),
    (r"\Gamma", "Γ"),
]

_ENV_WRAPPER_RE = re.compile(
    r"\\(?:begin|end)\{(?:equation\*?|align\*?|gather\*?|math|displaymath)\}"
)
_LABEL_TAG_RE = re.compile(r"\\(?:label|tag|eqref)\{[^}]*\}")
_UNESCAPED_PERCENT_RE = re.compile(r"(?<!\\)%")


def has_latex_installed() -> bool:
    """Return True if both ``pdflatex`` and ``dvisvgm`` are available on PATH."""
    return bool(shutil.which("pdflatex") and shutil.which("dvisvgm"))


def _strip_math_delimiters(text: str) -> str:
    """Iteratively strip surrounding LaTeX display/inline math delimiters."""
    s = text.strip()
    changed = True
    while changed and s:
        changed = False
        for left, right in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
            if len(s) >= len(left) + len(right) and s.startswith(left) and s.endswith(right):
                s = s[len(left) : len(s) - len(right)].strip()
                changed = True
                break
    return s


def sanitize_latex(expr: str) -> str:
    """Normalize a raw LaTeX expression so Manim ``MathTex`` can compile it safely.

    Performs:
    - Stripping surrounding ``$``, ``$$``, ``\\[``, ``\\]``, ``\\(``, ``\\)`` delimiters.
    - Removing outer ``equation``/``align`` environments and ``\\label``/``\\tag`` macros.
    - Converting common Unicode math symbols and Greek letters to LaTeX commands.
    - Escaping unescaped ``%`` signs.
    """
    if not expr:
        return ""

    s = _strip_math_delimiters(expr)
    s = _ENV_WRAPPER_RE.sub("", s)
    s = _LABEL_TAG_RE.sub("", s)

    for char, cmd in _UNICODE_TO_LATEX.items():
        if char in s:
            s = s.replace(char, cmd)

    s = _UNESCAPED_PERCENT_RE.sub(r"\\%", s)
    # Collapse repeated horizontal spaces without disturbing explicit line breaks (\\)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def _extract_brace_group(text: str, start_idx: int) -> tuple[str, int] | None:
    """Extract balanced ``{...}`` content starting at ``start_idx``.

    Returns ``(inner_content, next_index_after_closing_brace)`` or ``None`` if unmatched.
    """
    if start_idx >= len(text) or text[start_idx] != "{":
        return None
    depth = 0
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx + 1 : idx], idx + 1
    return None


def _replace_command_2args(text: str, command: str, formatter) -> str:
    """Replace all occurrences of ``\\command{a}{b}`` (including nested ones)."""
    needle = f"\\{command}"
    while True:
        pos = text.find(needle)
        if pos == -1:
            break
        cursor = pos + len(needle)
        # Ensure we matched the full command name (not a prefix of another command)
        if cursor < len(text) and text[cursor].isalpha():
            # Skip past this false match by searching after cursor
            next_pos = text.find(needle, cursor)
            if next_pos == -1:
                break
            # Replace only from next_pos by recursing on suffix
            return text[:cursor] + _replace_command_2args(text[cursor:], command, formatter)

        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        first = _extract_brace_group(text, cursor)
        if first is None:
            break
        arg1, cursor = first
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        second = _extract_brace_group(text, cursor)
        if second is None:
            break
        arg2, end_idx = second
        # Recursively simplify nested arguments
        arg1_clean = _replace_command_2args(arg1, command, formatter)
        arg2_clean = _replace_command_2args(arg2, command, formatter)
        replacement = formatter(arg1_clean, arg2_clean)
        text = text[:pos] + replacement + text[end_idx:]
    return text


def _replace_command_1arg(text: str, command: str, formatter) -> str:
    """Replace all occurrences of ``\\command{a}`` (including nested ones)."""
    needle = f"\\{command}"
    search_start = 0
    while True:
        pos = text.find(needle, search_start)
        if pos == -1:
            break
        cursor = pos + len(needle)
        if cursor < len(text) and text[cursor].isalpha():
            search_start = cursor
            continue
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        group = _extract_brace_group(text, cursor)
        if group is None:
            search_start = cursor
            continue
        arg, end_idx = group
        arg_clean = _replace_command_1arg(arg, command, formatter)
        replacement = formatter(arg_clean)
        text = text[:pos] + replacement + text[end_idx:]
        search_start = pos + len(replacement)
    return text


def _needs_parens(expr: str) -> bool:
    """Check whether a fraction numerator/denominator needs parentheses in plain text."""
    stripped = expr.strip()
    if stripped.startswith("(") and stripped.endswith(")"):
        return False
    return any(op in stripped for op in (" + ", " - ", "+", "-")) and len(stripped) > 2


def latex_to_readable_text(expr: str) -> str:
    """Convert a LaTeX math string into clean, human-readable Unicode text.

    Used as a resilient visual fallback whenever ``MathTex`` compilation fails or
    TeX binaries are unavailable. Example:
    ``\\frac{QK^T}{\\sqrt{d_k}}`` -> ``QK^T / sqrt(d_k)``.
    """
    if not expr:
        return ""

    s = _strip_math_delimiters(expr)
    s = _ENV_WRAPPER_RE.sub("", s)
    s = _LABEL_TAG_RE.sub("", s)

    # Remove sizing / layout directives that carry no plain-text meaning
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg|displaystyle|textstyle)\b", "", s)
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\:", " ").replace(r"\!", "")
    s = s.replace(r"\quad", " ").replace(r"\qquad", "  ")
    s = s.replace(r"\%", "%")

    # Unwrap styling macros (\text{...}, \mathrm{...}, \mathbf{...}, etc.)
    for style_cmd in (
        "text",
        "textrm",
        "textbf",
        "textit",
        "mathrm",
        "mathbf",
        "mathit",
        "mathcal",
        "mathbb",
        "mathsf",
        "operatorname",
        "hat",
        "bar",
        "tilde",
        "vec",
        "overline",
    ):
        s = _replace_command_1arg(s, style_cmd, lambda a: a)

    # Convert \sqrt{x} -> sqrt(x)
    s = _replace_command_1arg(s, "sqrt", lambda a: f"sqrt({a})")

    # Convert \frac{a}{b} and \dfrac{a}{b} -> a / b
    def _fmt_frac(num: str, den: str) -> str:
        n = f"({num})" if _needs_parens(num) else num
        d = f"({den})" if _needs_parens(den) else den
        return f"{n} / {d}"

    for frac_cmd in ("dfrac", "tfrac", "frac"):
        s = _replace_command_2args(s, frac_cmd, _fmt_frac)

    # Replace LaTeX symbol commands with Unicode equivalents (longest commands first)
    for cmd, sym in sorted(_LATEX_TO_UNICODE, key=lambda pair: len(pair[0]), reverse=True):
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", sym, s)

    # Replace common math function commands (\log, \exp, \softmax, \sin, \cos, \max, \min, \arg)
    s = re.sub(
        r"\\(softmax|log|ln|exp|sin|cos|tan|max|min|argmax|argmin|lim|det|dim|Pr|tanh|relu|sigmoid)\b",
        r"\1",
        s,
    )

    # Remove any remaining unknown leading backslashes on commands
    s = re.sub(r"\\([A-Za-z]+)", r"\1", s)

    # Strip grouping braces while preserving readable sub/superscripts
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s

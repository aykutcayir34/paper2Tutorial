"""Deterministic, zero-API-key mock LLM provider for offline demos and testing."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel

from paper2tutorial.config import LLMConfig
from paper2tutorial.ingestion.base import extract_latex_equations, parse_authors_string
from paper2tutorial.llm.base import BaseLLMProvider
from paper2tutorial.models import (
    ArchitectureDiagramSpec,
    ArchitectureEdge,
    ArchitectureNode,
    Language,
    MathStep,
    MetricBar,
    NarrationMode,
    PaperAnalysis,
    SceneSpec,
    Storyboard,
)

T = TypeVar("T", bound=BaseModel)

_TURKISH_CHARS_RE = re.compile(r"[ğşçıİöüĞŞÖÜÇ]")
_IGNORED_HEADINGS = frozenset(
    {
        "required json schema",
        "instructions",
        "constraints",
        "paper content",
        "paper analysis",
        "output format",
        "validation error",
        "previous output",
    }
)


class MockLLMProvider(BaseLLMProvider):
    """Deterministic zero-API-key LLM provider for demo mode and automated tests.

    Produces rich, schema-valid ``PaperAnalysis`` and ``Storyboard`` objects in Turkish
    or English, dynamically incorporating titles, headings, and equations found in the
    prompt context while sizing narration word counts accurately to the target duration.
    """

    def __init__(self, config: LLMConfig | None = None) -> None:
        super().__init__(config or LLMConfig(provider="mock"))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float | None = None,
    ) -> str:
        """Generate deterministic text for Manim code, narration editing, or general prompts."""
        combined = f"{system_prompt}\n{prompt}"
        lower = combined.lower()
        lang = self._detect_language(prompt, system_prompt)

        if self._is_manim_request(lower):
            return self._generate_manim_code(prompt, lang)

        if self._is_compression_request(lower):
            return self._compress_narration(prompt, lang)

        if self._is_expansion_request(lower):
            return self._expand_narration(prompt, lang)

        if lang == "tr":
            return (
                "Bu çalışma, derin öğrenme modellerinde uzun menzilli bağımlılıkları verimli "
                "biçimde yakalayan ölçeklenebilir bir mimari sunmaktadır. Öz-dikkat mekanizması "
                "sayesinde tüm konumlar paralel olarak işlenir ve eğitim kararlılığı belirgin "
                "biçimde artar."
            )
        return (
            "This research introduces a scalable neural architecture that captures long-range "
            "dependencies efficiently. By replacing sequential bottlenecks with parallel "
            "self-attention, the model improves both representation quality and training throughput."
        )

    def generate_structured(
        self,
        prompt: str,
        response_model: type[T],
        system_prompt: str = "",
    ) -> T:
        """Return a deterministic, richly populated Pydantic model for supported schemas."""
        if response_model is PaperAnalysis:
            return self._build_paper_analysis(prompt, system_prompt)  # type: ignore[return-value]
        if response_model is Storyboard:
            return self._build_storyboard(prompt, system_prompt)  # type: ignore[return-value]
        if response_model is SceneSpec:
            sb = self._build_storyboard(prompt, system_prompt)
            return sb.scenes[0]  # type: ignore[return-value]
        return super().generate_structured(prompt, response_model, system_prompt)

    # ------------------------------------------------------------------
    # Context extraction helpers
    # ------------------------------------------------------------------

    def _detect_language(self, prompt: str, system_prompt: str) -> Language:
        """Infer requested output language (``'tr'`` or ``'en'``) from prompt context."""
        combined = f"{system_prompt}\n{prompt}"

        explicit_tr = re.search(
            r"(?:language|lang|dil)\s*[:=]\s*['\"]?(?:tr|turkish|türkçe)['\"]?"
            r"|\b(?:in turkish|write in turkish|türkçe olarak|türkçe anlatım)\b",
            combined,
            re.IGNORECASE,
        )
        explicit_en = re.search(
            r"(?:language|lang|dil)\s*[:=]\s*['\"]?(?:en|english|ingilizce)['\"]?"
            r"|\b(?:in english|write in english|english narration)\b",
            combined,
            re.IGNORECASE,
        )

        if explicit_tr and not explicit_en:
            return "tr"
        if explicit_en and not explicit_tr:
            return "en"
        if explicit_tr and explicit_en:
            # Prefer whichever appears later (usually the specific request)
            return "tr" if explicit_tr.start() > explicit_en.start() else "en"

        # Heuristic fallback: check for Turkish-specific characters/keywords
        if _TURKISH_CHARS_RE.search(combined) or re.search(
            r"\b(?:türkçe|makale|mimari|özet|denklem|sahne)\b",
            combined,
            re.IGNORECASE,
        ):
            return "tr"
        return "en"

    def _detect_narration_mode(self, prompt: str, system_prompt: str) -> NarrationMode:
        """Infer narration mode (``'voice'``, ``'text'``, or ``'voice_and_text'``)."""
        combined = f"{system_prompt}\n{prompt}"
        match = re.search(
            r"narration[_\s-]*mode\s*[:=]\s*['\"]?(voice_and_text|voice|text)['\"]?",
            combined,
            re.IGNORECASE,
        )
        if match:
            mode = match.group(1).lower()
            if mode in ("voice", "text", "voice_and_text"):
                return mode  # type: ignore[return-value]

        lower = combined.lower()
        if "voice_and_text" in lower or "voice and text" in lower:
            return "voice_and_text"
        if "text-only" in lower or "text only" in lower or "silent narration" in lower:
            return "text"
        return "voice"

    def _detect_duration_bounds(
        self,
        prompt: str,
        system_prompt: str,
    ) -> tuple[float, float, float]:
        """Extract ``(target_sec, min_sec, max_sec)`` from prompt context with safe defaults."""
        combined = f"{system_prompt}\n{prompt}"

        min_sec = 180.0
        max_sec = 600.0
        target_sec = 300.0

        min_match = re.search(r"min[_\s]*duration(?:[_\s]*sec)?\s*[:=]\s*(\d+(?:\.\d+)?)", combined, re.IGNORECASE)
        max_match = re.search(r"max[_\s]*duration(?:[_\s]*sec)?\s*[:=]\s*(\d+(?:\.\d+)?)", combined, re.IGNORECASE)
        target_match = re.search(
            r"target[_\s]*duration(?:[_\s]*sec)?\s*[:=]\s*(\d+(?:\.\d+)?)"
            r"|target[_\s]*sec\s*[:=]\s*(\d+(?:\.\d+)?)"
            r"|\b(\d{2,3}(?:\.\d+)?)\s*(?:seconds|secs|sec|saniye)\b",
            combined,
            re.IGNORECASE,
        )

        if min_match:
            min_sec = max(10.0, float(min_match.group(1)))
        if max_match:
            max_sec = max(min_sec, float(max_match.group(1)))
        if target_match:
            raw_val = next(g for g in target_match.groups() if g is not None)
            target_sec = float(raw_val)

        # Keep target within [min_sec, max_sec]
        target_sec = max(min_sec, min(max_sec, target_sec))
        return round(target_sec, 1), round(min_sec, 1), round(max_sec, 1)

    def _extract_title(self, prompt: str, lang: Language) -> str:
        """Extract the paper title from JSON fields, labeled lines, or Markdown H1 headings."""
        for pattern in (
            r'"paper_title"\s*:\s*"([^"]{3,200})"',
            r'"title"\s*:\s*"([^"]{3,200})"',
            r"(?im)^\s*(?:paper\s+)?(?:title|başlık)\s*[:\-]\s*(.+?)\s*$",
            r"(?m)^#\s+(.+?)\s*$",
        ):
            match = re.search(pattern, prompt)
            if match:
                candidate = re.sub(r"\s+", " ", match.group(1)).strip().strip('"\'')
                if candidate and candidate.lower() not in _IGNORED_HEADINGS:
                    return candidate

        return (
            "Attention Is All You Need"
            if lang == "en"
            else "Attention Is All You Need: Transformer Mimarisi"
        )

    def _extract_authors(self, prompt: str) -> list[str]:
        """Extract author names from JSON or ``Authors:`` lines in the prompt."""
        json_match = re.search(r'"authors"\s*:\s*(\[[^\]]*\])', prompt)
        if json_match:
            try:
                loaded = json.loads(json_match.group(1))
                if isinstance(loaded, list) and loaded:
                    return [str(a).strip() for a in loaded if str(a).strip()]
            except json.JSONDecodeError:
                pass

        line_match = re.search(r"(?im)^\s*authors?\s*[:\-]\s*(.+?)\s*$", prompt)
        if line_match:
            parsed = parse_authors_string(line_match.group(1))
            if parsed:
                return parsed

        return ["Ashish Vaswani", "Noam Shazeer", "Niki Parmar"]

    def _extract_headings(self, prompt: str) -> list[str]:
        """Extract section headings mentioned in the prompt."""
        headings: list[str] = []
        seen: set[str] = set()

        def _add(h: str) -> None:
            cleaned = re.sub(r"\s+", " ", h).strip().strip('"\'')
            lower = cleaned.lower()
            if not cleaned or len(cleaned) > 90 or lower in _IGNORED_HEADINGS or lower in seen:
                return
            seen.add(lower)
            headings.append(cleaned)

        for match in re.finditer(r'"heading"\s*:\s*"([^"]{2,90})"', prompt):
            _add(match.group(1))

        for match in re.finditer(r"(?m)^#{2,3}\s+(.+?)\s*$", prompt):
            _add(match.group(1))

        for match in re.finditer(r"(?m)^\s*\d+(?:\.\d+)?\.?\s+([A-Z][A-Za-z0-9\s\-]{2,60})$", prompt):
            _add(match.group(1))

        return headings[:8]

    def _extract_equations(self, prompt: str) -> list[str]:
        """Extract LaTeX equations from the prompt context."""
        found: list[str] = []
        seen: set[str] = set()

        def _add(eq: str) -> None:
            cleaned = re.sub(r"\s+", " ", eq).strip()
            if len(cleaned) < 4 or cleaned in seen:
                return
            seen.add(cleaned)
            found.append(cleaned)

        for match in re.finditer(r'"latex"\s*:\s*"([^"]{4,260})"', prompt):
            try:
                decoded = json.loads(f'"{match.group(1)}"')
            except json.JSONDecodeError:
                decoded = match.group(1)
            _add(decoded)

        for eq in extract_latex_equations(prompt):
            _add(eq)

        return found[:6]

    # ------------------------------------------------------------------
    # PaperAnalysis builder
    # ------------------------------------------------------------------

    def _build_paper_analysis(self, prompt: str, system_prompt: str) -> PaperAnalysis:
        lang = self._detect_language(prompt, system_prompt)
        title = self._extract_title(prompt, lang)
        authors = self._extract_authors(prompt)
        headings = self._extract_headings(prompt)
        extracted_eqs = self._extract_equations(prompt)

        equations = self._build_math_steps(extracted_eqs, lang)
        arch_diagram = self._build_architecture_diagram(lang)
        flow_diagram = self._build_flowchart_diagram(lang)
        metrics = self._build_benchmark_metrics(lang)

        if lang == "tr":
            steps = [
                "Girdi dizisi token gömmelerine ve konumsal kodlamalara dönüştürülür.",
                "Sorgu (Q), Anahtar (K) ve Değer (V) izdüşümleri ile ölçeklenmiş öz-dikkat hesaplanır.",
                "Çok başlı dikkat katmanları farklı anlamsal alt uzaylardan bilgiyi paralel olarak birleştirir.",
                "Artık bağlantılar, katman normalizasyonu ve ileri beslemeli ağ ile derin temsiller rafine edilir.",
                "Çıktı dağılımı çapraz entropi kaybı ve ısıtmalı öğrenme oranı çizelgesiyle optimize edilir.",
            ]
            if headings:
                steps[0] = f"'{headings[0]}' aşamasında girdi verisi ve problem temsili hazırlanır."
                if len(headings) > 1:
                    steps[1] = f"'{headings[1]}' bölümündeki temel mekanizma ile ilişkisel özellikler çıkarılır."

            return PaperAnalysis(
                title=title,
                authors=authors,
                one_line_hook=(
                    f"{title}, ardışık yineleme darboğazını ortadan kaldırarak paralel öz-dikkat "
                    "ile uzun menzilli bağlamı hızla öğreten modern bir mimari sunar."
                ),
                problem_statement=(
                    "Geleneksel yinelemeli sinir ağları dizileri adım adım işlediği için hem "
                    "paralelleştirmeyi sınırlar hem de uzak token'lar arasındaki gradyan akışını "
                    "zayıflatır. Bu durum büyük ölçekli eğitimde yüksek maliyet ve bilgi kaybı doğurur."
                ),
                core_intuition=(
                    "Her token, dizideki diğer tüm token'lara tek adımda doğrudan bakabilmelidir. "
                    "Sorgu-Anahtar benzerliği ağırlıkları belirlerken Değer vektörlerinin ağırlıklı "
                    "toplamı bağlama duyarlı yeni temsili üretir."
                ),
                methodology_steps=steps,
                architecture_diagram=arch_diagram,
                flowchart_diagram=flow_diagram,
                key_equations=equations,
                results_summary=(
                    "Önerilen yöntem, standart kıyaslama veri kümelerinde önceki yinelemeli ve "
                    "evrişimli modellere kıyasla daha yüksek doğruluk elde ederken eğitim süresini "
                    "önemli ölçüde azaltmaktadır."
                ),
                benchmark_metrics=metrics,
                limitations=[
                    "Standart öz-dikkat bellek ve işlem karmaşıklığı dizi uzunluğunun karesiyle O(n^2) büyür.",
                    "Çok küçük veri kümelerinde ek düzenlileştirme veya ön eğitim gerektirebilir.",
                    "Çok uzun bağlam pencerelerinde konumsal genelleme ek tekniklere ihtiyaç duyar.",
                ],
                key_takeaways=[
                    "Öz-dikkat mekanizması tüm token çiftleri arasında O(1) yol uzunluğu sağlar.",
                    "Çok başlı yapı, sözdizimsel ve anlamsal ilişkileri aynı anda yakalar.",
                    "Paralel hesaplama sayesinde büyük veri kümelerinde eğitim verimliliği katlanır.",
                    "Artık bağlantılar ve katman normalizasyonu derin bloklarda kararlı yakınsama sunar.",
                ],
            )

        steps_en = [
            "Map raw inputs into dense token embeddings combined with positional encodings.",
            "Project representations into Query (Q), Key (K), and Value (V) spaces for scaled self-attention.",
            "Aggregate multiple attention heads in parallel to capture diverse relational subspaces.",
            "Apply residual connections, layer normalization, and position-wise feed-forward blocks.",
            "Optimize output token probabilities via cross-entropy loss and scheduled learning-rate warmup.",
        ]
        if headings:
            steps_en[0] = f"Prepare structured representations following the '{headings[0]}' formulation."
            if len(headings) > 1:
                steps_en[1] = f"Compute core relational features introduced in '{headings[1]}'."

        return PaperAnalysis(
            title=title,
            authors=authors,
            one_line_hook=(
                f"{title} replaces sequential recurrence bottlenecks with parallel self-attention "
                "to model long-range dependencies faster and more accurately."
            ),
            problem_statement=(
                "Recurrent models process sequences one step at a time, blocking GPU parallelization "
                "and forcing distant tokens to communicate across long gradient paths. This slows "
                "training and degrades long-range dependency modeling."
            ),
            core_intuition=(
                "Allow every token to attend directly to every other token in a single constant-depth "
                "operation. Scaled Query-Key dot products score relevance, and a weighted sum of "
                "Values synthesizes a context-aware representation."
            ),
            methodology_steps=steps_en,
            architecture_diagram=arch_diagram,
            flowchart_diagram=flow_diagram,
            key_equations=equations,
            results_summary=(
                "Across standard benchmarks, the proposed architecture surpasses prior recurrent "
                "and convolutional baselines while requiring a fraction of the training compute."
            ),
            benchmark_metrics=metrics,
            limitations=[
                "Full self-attention scales quadratically O(n^2) in memory and compute with sequence length.",
                "Requires careful learning-rate warmup and normalization for deep training stability.",
                "Extrapolating beyond training context lengths benefits from relative positional schemes.",
            ],
            key_takeaways=[
                "Direct token-to-token attention reduces maximum dependency path length to O(1).",
                "Multi-head projections learn complementary syntactic and semantic patterns in parallel.",
                "Parallel sequence computation dramatically accelerates large-scale training.",
                "Residual connections and layer normalization keep deep stacks stable and expressive.",
            ],
        )

    def _build_math_steps(self, extracted_eqs: list[str], lang: Language) -> list[MathStep]:
        """Construct at least 3 well-formed MathStep entries, incorporating extracted equations."""
        defaults_tr = [
            MathStep(
                latex=r"\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
                plain_text="Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V",
                explanation="Sorgu ve Anahtar iç çarpımları boyutun kareköküyle ölçeklenir, ardından softmax ağırlıkları Değer matrisiyle çarpılır.",
                highlight_terms=["QK^T", r"\sqrt{d_k}", "V"],
            ),
            MathStep(
                latex=r"\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)W^O",
                plain_text="MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O",
                explanation="Farklı dikkat başlıkları paralel alt uzaylarda hesaplanır ve tek bir doğrusal izdüşüm matrisi W^O ile birleştirilir.",
                highlight_terms=[r"\mathrm{Concat}", "W^O"],
            ),
            MathStep(
                latex=r"\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta(y_i \mid x_i)",
                plain_text="L(theta) = -(1/N) sum_{i=1..N} log p_theta(y_i | x_i)",
                explanation="Model parametreleri, doğru hedef çıktının negatif log-olasılığını en aza indirecek şekilde güncellenir.",
                highlight_terms=[r"\mathcal{L}(\theta)", r"p_\theta(y_i \mid x_i)"],
            ),
        ]
        defaults_en = [
            MathStep(
                latex=r"\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
                plain_text="Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V",
                explanation="Dot products between queries and keys are scaled by sqrt(d_k) to stabilize softmax gradients before weighting values.",
                highlight_terms=["QK^T", r"\sqrt{d_k}", "V"],
            ),
            MathStep(
                latex=r"\mathrm{MultiHead}(Q, K, V) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)W^O",
                plain_text="MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O",
                explanation="Parallel attention heads inspect distinct representation subspaces and merge via an output projection W^O.",
                highlight_terms=[r"\mathrm{Concat}", "W^O"],
            ),
            MathStep(
                latex=r"\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N} \log p_\theta(y_i \mid x_i)",
                plain_text="L(theta) = -(1/N) sum_{i=1..N} log p_theta(y_i | x_i)",
                explanation="Parameters are optimized by minimizing the average negative log-likelihood of target outputs.",
                highlight_terms=[r"\mathcal{L}(\theta)", r"p_\theta(y_i \mid x_i)"],
            ),
        ]
        defaults = defaults_tr if lang == "tr" else defaults_en

        steps: list[MathStep] = []
        seen_latex: set[str] = set()

        for idx, eq in enumerate(extracted_eqs[:3]):
            clean_eq = eq.strip()
            if clean_eq and clean_eq not in seen_latex:
                seen_latex.add(clean_eq)
                explanation = (
                    f"Makaleden çıkarılan {idx + 1}. temel denklem, modelin matematiksel dönüşümünü tanımlar."
                    if lang == "tr"
                    else f"Core equation #{idx + 1} extracted directly from the paper defining the model formulation."
                )
                steps.append(
                    MathStep(
                        latex=clean_eq,
                        plain_text=clean_eq,
                        explanation=explanation,
                        highlight_terms=[clean_eq.split("=")[0].strip()[:24]],
                    )
                )

        for default_step in defaults:
            if len(steps) >= 3:
                break
            if default_step.latex not in seen_latex:
                seen_latex.add(default_step.latex)
                steps.append(default_step)

        return steps

    def _build_architecture_diagram(self, lang: Language) -> ArchitectureDiagramSpec:
        if lang == "tr":
            nodes = [
                ArchitectureNode(id="input_emb", label="Girdi Gömmesi", sublabel="Token + Konum", category="input", layer=0),
                ArchitectureNode(id="qkv_proj", label="Q / K / V İzdüşümü", sublabel="Doğrusal Katmanlar", category="process", layer=1),
                ArchitectureNode(id="mha", label="Çok Başlı Dikkat", sublabel="Scaled Dot-Product", category="math", layer=2),
                ArchitectureNode(id="norm1", label="Topla & Normalize", sublabel="Residual + LayerNorm", category="process", layer=3),
                ArchitectureNode(id="ffn", label="İleri Beslemeli Ağ", sublabel="MLP + Aktivasyon", category="model", layer=4),
                ArchitectureNode(id="output_head", label="Çıktı Başlığı", sublabel="Linear + Softmax", category="output", layer=5),
            ]
            edges = [
                ArchitectureEdge(source="input_emb", target="qkv_proj", label="X"),
                ArchitectureEdge(source="qkv_proj", target="mha", label="Q, K, V"),
                ArchitectureEdge(source="mha", target="norm1", label="Bağlam"),
                ArchitectureEdge(source="norm1", target="ffn", label="H_1"),
                ArchitectureEdge(source="ffn", target="output_head", label="H_out"),
            ]
            title = "Model Mimarisi Akışı"
        else:
            nodes = [
                ArchitectureNode(id="input_emb", label="Input Embedding", sublabel="Token + Position", category="input", layer=0),
                ArchitectureNode(id="qkv_proj", label="Q / K / V Projection", sublabel="Linear Layers", category="process", layer=1),
                ArchitectureNode(id="mha", label="Multi-Head Attention", sublabel="Scaled Dot-Product", category="math", layer=2),
                ArchitectureNode(id="norm1", label="Add & Norm", sublabel="Residual + LayerNorm", category="process", layer=3),
                ArchitectureNode(id="ffn", label="Feed-Forward Network", sublabel="Position-wise MLP", category="model", layer=4),
                ArchitectureNode(id="output_head", label="Output Head", sublabel="Linear + Softmax", category="output", layer=5),
            ]
            edges = [
                ArchitectureEdge(source="input_emb", target="qkv_proj", label="X"),
                ArchitectureEdge(source="qkv_proj", target="mha", label="Q, K, V"),
                ArchitectureEdge(source="mha", target="norm1", label="Context"),
                ArchitectureEdge(source="norm1", target="ffn", label="H_1"),
                ArchitectureEdge(source="ffn", target="output_head", label="H_out"),
            ]
            title = "Core Model Architecture"

        return ArchitectureDiagramSpec(
            title=title,
            layout="horizontal",
            nodes=nodes,
            edges=edges,
            highlight_sequence=[n.id for n in nodes],
        )

    def _build_flowchart_diagram(self, lang: Language) -> ArchitectureDiagramSpec:
        if lang == "tr":
            nodes = [
                ArchitectureNode(id="f_in", label="Ham Dizi", sublabel="Metin / Özellikler", category="input", layer=0),
                ArchitectureNode(id="f_tok", label="Tokenizasyon & Gömme", sublabel="Vektör Uzayı", category="process", layer=1),
                ArchitectureNode(id="f_enc", label="Kodlayıcı Blokları", sublabel="N x Öz-Dikkat", category="model", layer=2),
                ArchitectureNode(id="f_check", label="Eğitim mi Çıkarım mı?", sublabel="Kayıp vs Üretim", category="decision", layer=3),
                ArchitectureNode(id="f_out", label="Hedef Tahmini", sublabel="Olasılık Dağılımı", category="output", layer=4),
            ]
            edges = [
                ArchitectureEdge(source="f_in", target="f_tok", label="Ön işleme"),
                ArchitectureEdge(source="f_tok", target="f_enc", label="Gömme"),
                ArchitectureEdge(source="f_enc", target="f_check", label="Temsiller"),
                ArchitectureEdge(source="f_check", target="f_out", label="Çıktı"),
            ]
            title = "Uçtan Uca Yöntem Akış Şeması"
        else:
            nodes = [
                ArchitectureNode(id="f_in", label="Raw Sequence", sublabel="Text / Features", category="input", layer=0),
                ArchitectureNode(id="f_tok", label="Tokenize & Embed", sublabel="Vector Space", category="process", layer=1),
                ArchitectureNode(id="f_enc", label="Encoder Stack", sublabel="N x Self-Attention", category="model", layer=2),
                ArchitectureNode(id="f_check", label="Train or Infer?", sublabel="Loss vs Decoding", category="decision", layer=3),
                ArchitectureNode(id="f_out", label="Target Prediction", sublabel="Token Distribution", category="output", layer=4),
            ]
            edges = [
                ArchitectureEdge(source="f_in", target="f_tok", label="Preprocess"),
                ArchitectureEdge(source="f_tok", target="f_enc", label="Embed"),
                ArchitectureEdge(source="f_enc", target="f_check", label="Hidden States"),
                ArchitectureEdge(source="f_check", target="f_out", label="Decode"),
            ]
            title = "End-to-End Methodology Flowchart"

        return ArchitectureDiagramSpec(
            title=title,
            layout="vertical",
            nodes=nodes,
            edges=edges,
            highlight_sequence=[n.id for n in nodes],
        )

    def _build_concept_diagram(self, lang: Language) -> ArchitectureDiagramSpec:
        if lang == "tr":
            nodes = [
                ArchitectureNode(id="c_rnn", label="Ardışık RNN", sublabel="O(n) Adım Darboğazı", category="input", layer=0),
                ArchitectureNode(id="c_prob", label="Uzun Menzil Kaybı", sublabel="Zayıflayan Gradyan", category="decision", layer=1),
                ArchitectureNode(id="c_attn", label="Paralel Öz-Dikkat", sublabel="O(1) Doğrudan Bağlantı", category="math", layer=2),
                ArchitectureNode(id="c_gain", label="Hızlı & Zengin Öğrenme", sublabel="Yüksek Ölçeklenebilirlik", category="output", layer=3),
            ]
            edges = [
                ArchitectureEdge(source="c_rnn", target="c_prob", label="Sıralı bağımlılık"),
                ArchitectureEdge(source="c_prob", target="c_attn", label="Çözüm"),
                ArchitectureEdge(source="c_attn", target="c_gain", label="Sonuç"),
            ]
            title = "Problemden Temel Sezgiye Geçiş"
        else:
            nodes = [
                ArchitectureNode(id="c_rnn", label="Sequential RNN", sublabel="O(n) Step Bottleneck", category="input", layer=0),
                ArchitectureNode(id="c_prob", label="Long-Range Decay", sublabel="Vanishing Gradients", category="decision", layer=1),
                ArchitectureNode(id="c_attn", label="Parallel Self-Attention", sublabel="O(1) Direct Path", category="math", layer=2),
                ArchitectureNode(id="c_gain", label="Faster & Richer Learning", sublabel="High Scalability", category="output", layer=3),
            ]
            edges = [
                ArchitectureEdge(source="c_rnn", target="c_prob", label="Serial bottleneck"),
                ArchitectureEdge(source="c_prob", target="c_attn", label="Key insight"),
                ArchitectureEdge(source="c_attn", target="c_gain", label="Outcome"),
            ]
            title = "From Sequential Bottleneck to Parallel Intuition"

        return ArchitectureDiagramSpec(
            title=title,
            layout="horizontal",
            nodes=nodes,
            edges=edges,
            highlight_sequence=[n.id for n in nodes],
        )

    def _build_benchmark_metrics(self, lang: Language) -> list[MetricBar]:
        if lang == "tr":
            return [
                MetricBar(label="Temel LSTM", value=24.6, unit="BLEU", is_ours=False),
                MetricBar(label="Evrişimli S2S", value=25.2, unit="BLEU", is_ours=False),
                MetricBar(label="Önerilen (Taban)", value=27.3, unit="BLEU", is_ours=False),
                MetricBar(label="Önerilen (Büyük)", value=28.4, unit="BLEU", is_ours=True),
            ]
        return [
            MetricBar(label="LSTM Baseline", value=24.6, unit="BLEU", is_ours=False),
            MetricBar(label="ConvS2S", value=25.2, unit="BLEU", is_ours=False),
            MetricBar(label="Proposed (Base)", value=27.3, unit="BLEU", is_ours=False),
            MetricBar(label="Proposed (Large)", value=28.4, unit="BLEU", is_ours=True),
        ]

    # ------------------------------------------------------------------
    # Storyboard builder (8 scenes, tightly duration-budgeted)
    # ------------------------------------------------------------------

    def _build_storyboard(self, prompt: str, system_prompt: str) -> Storyboard:
        lang = self._detect_language(prompt, system_prompt)
        narration_mode = self._detect_narration_mode(prompt, system_prompt)
        target_sec, min_sec, max_sec = self._detect_duration_bounds(prompt, system_prompt)
        title = self._extract_title(prompt, lang)
        authors = self._extract_authors(prompt)
        extracted_eqs = self._extract_equations(prompt)

        math_steps = self._build_math_steps(extracted_eqs, lang)
        arch_diagram = self._build_architecture_diagram(lang)
        flow_diagram = self._build_flowchart_diagram(lang)
        concept_diagram = self._build_concept_diagram(lang)
        metrics = self._build_benchmark_metrics(lang)

        # Effective WPM mirrors DurationConfig defaults
        if narration_mode == "text":
            wpm = 145.0 if lang == "tr" else 165.0
        else:
            wpm = 130.0 if lang == "tr" else 150.0

        padding_sec = 0.8
        weights = [0.08, 0.12, 0.13, 0.16, 0.15, 0.13, 0.12, 0.11]

        # Allocate exact scene durations summing to target_sec
        durations = [round(target_sec * w, 2) for w in weights]
        diff = round(target_sec - sum(durations), 2)
        durations[-1] = round(durations[-1] + diff, 2)

        scene_templates = self._scene_blueprints(
            title=title,
            lang=lang,
            concept_diagram=concept_diagram,
            flow_diagram=flow_diagram,
            arch_diagram=arch_diagram,
            math_steps=math_steps,
            metrics=metrics,
        )

        scenes: list[SceneSpec] = []
        for idx, (blueprint, dur_sec) in enumerate(zip(scene_templates, durations)):
            speech_sec = max(dur_sec - padding_sec, dur_sec * 0.8)
            target_words = max(14, round(speech_sec * wpm / 60.0))
            narration = self._compose_sized_narration(
                sentences=blueprint["sentences"],
                target_words=target_words,
                lang=lang,
            )
            captions = self._build_captions(narration, count=3)

            scenes.append(
                SceneSpec(
                    scene_id=blueprint["scene_id"],
                    index=idx,
                    title=blueprint["title"],
                    visual_type=blueprint["visual_type"],
                    narration_text=narration,
                    on_screen_captions=captions,
                    key_points=blueprint["key_points"],
                    equations=blueprint.get("equations", []),
                    diagram=blueprint.get("diagram"),
                    metrics=blueprint.get("metrics", []),
                    target_duration_sec=dur_sec,
                    visual_notes=blueprint["visual_notes"],
                )
            )

        return Storyboard(
            paper_title=title,
            authors=authors,
            language=lang,
            narration_mode=narration_mode,
            target_duration_sec=target_sec,
            min_duration_sec=min_sec,
            max_duration_sec=max_sec,
            scenes=scenes,
        )

    def _scene_blueprints(
        self,
        title: str,
        lang: Language,
        concept_diagram: ArchitectureDiagramSpec,
        flow_diagram: ArchitectureDiagramSpec,
        arch_diagram: ArchitectureDiagramSpec,
        math_steps: list[MathStep],
        metrics: list[MetricBar],
    ) -> list[dict]:
        """Return 8 rich scene definitions covering all required visual types."""
        if lang == "tr":
            return [
                {
                    "scene_id": "scene_01_title",
                    "title": f"{title}: Genel Bakış",
                    "visual_type": "title_card",
                    "key_points": [
                        "Ardışık darboğazlardan paralel öz-dikkate geçiş",
                        "Uçtan uca mimari, matematiksel sezgi ve deneysel sonuçlar",
                        "Modern yapay zekâ sistemlerinin temel yapı taşı",
                    ],
                    "visual_notes": "Başlık kartı, yazarlar ve ana motivasyon vurgusu animasyonlu girişle gösterilir.",
                    "sentences": [
                        f"Merhaba, bu eğitim videosunda {title} makalesini sıfırdan ve sezgisel bir yaklaşımla inceliyoruz.",
                        "Önce klasik sıralı modellerin neden tıkandığını görecek, ardından bu makalenin getirdiği temel fikri adım adım keşfedeceğiz.",
                        "Mimari bileşenleri, temel denklemleri ve kıyaslama metriklerini net görseller eşliğinde birlikte çözümleyeceğiz.",
                        "Amacımız sadece formülleri okumak değil, her tasarım kararının arkasındaki mühendislik mantığını kavramak olacak.",
                        "Hazırsanız derin öğrenmede dönüm noktası oluşturan bu çalışmanın problem tanımıyla başlayalım.",
                    ],
                },
                {
                    "scene_id": "scene_02_problem",
                    "title": "Problem ve Temel Sezgi",
                    "visual_type": "concept_diagram",
                    "diagram": concept_diagram,
                    "key_points": [
                        "RNN tabanlı modeller diziyi tek tek işler ve paralelleşemez",
                        "Uzak kelimeler arasındaki bilgi uzun zincirlerde zayıflar",
                        "Öz-dikkat her iki konumu tek adımda doğrudan bağlar",
                    ],
                    "visual_notes": "Soldan sağa kavramsal geçiş diyagramı adım adım vurgulanır.",
                    "sentences": [
                        "Geleneksel yinelemeli sinir ağları bir cümleyi baştan sona sırayla okumak zorundadır.",
                        "Her zaman adımı bir önceki gizli duruma bağlı olduğu için modern grafik kartlarının paralel hesaplama gücü tam kullanılamaz.",
                        "Üstelik uzun dizilerde cümlenin başındaki kritik bir bağlam, sona ulaşıncaya kadar gradyan zayıflaması nedeniyle kaybolabilir.",
                        "Bu makalenin temel sezgisi şaşırtıcı derecede sadedir: yinelemeyi tamamen bırakıp her token'ın diğer tüm token'lara doğrudan bakmasını sağlamak.",
                        "Böylece en uzak iki kelime arasındaki iletişim mesafesi dizi uzunluğundan bağımsız olarak sabit tek bir adıma iner.",
                        "Aynı anda tüm konumlar paralel hesaplandığı için eğitim süresi dramatik biçimde kısalır ve bağlamsal zenginlik artar.",
                        "Şimdi bu güçlü sezginin uçtan uca sistem akışına nasıl dönüştürüldüğüne bakalım.",
                    ],
                },
                {
                    "scene_id": "scene_03_flowchart",
                    "title": "Uçtan Uca Yöntem Akışı",
                    "visual_type": "flowchart",
                    "diagram": flow_diagram,
                    "key_points": [
                        "Token gömmeleri konumsal sinyallerle zenginleştirilir",
                        "Katmanlı kodlayıcı blokları bağlamsal temsiller üretir",
                        "Eğitimde kayıp hesaplanır, çıkarımda çıktı dağılımı örneklenir",
                    ],
                    "visual_notes": "Dikey akış şeması her aşamada oklar ve düğüm vurgularıyla ilerler.",
                    "sentences": [
                        "Sistemin genel iş akışı beş düzenli ve modüler aşamadan oluşur.",
                        "İlk adımda ham girdi dizisi alt-sözcük token'larına ayrılır ve yoğun gömme vektörlerine dönüştürülür.",
                        "Yineleme kullanılmadığı için sıralama bilgisini korumak adına bu vektörlere konumsal kodlamalar eklenir.",
                        "Ardından vektörler arka arkaya dizilmiş öz-dikkat ve ileri beslemeli kodlayıcı katmanlarından geçerek derin bağlamsal temsillere ulaşır.",
                        "Karar aşamasında eğitim modundaysak hedef etiketlerle çapraz entropi kaybı hesaplanır ve tüm ağırlıklar geri yayılımla güncellenir.",
                        "Çıkarım modunda ise model olasılık dağılımından en uygun sonraki çıktıları üreterek nihai sonucu oluşturur.",
                        "Bu sade boru hattı hem esnek hem de donanım dostu bir yapı sunar.",
                        "Şimdi bu blokların iç mimarisine daha yakından göz atalım.",
                    ],
                },
                {
                    "scene_id": "scene_04_architecture",
                    "title": "Model Mimarisi Derinlemesine İnceleme",
                    "visual_type": "architecture",
                    "diagram": arch_diagram,
                    "key_points": [
                        "Sorgu (Q), Anahtar (K) ve Değer (V) doğrusal izdüşümleri",
                        "Çok başlı dikkat farklı anlamsal ilişkileri eşzamanlı öğrenir",
                        "Artık bağlantılar ve katman normalizasyonu gradyan akışını korur",
                    ],
                    "visual_notes": "Yatay mimari blokları sırayla aydınlatılır ve Q/K/V veri akışı gösterilir.",
                    "sentences": [
                        "Mimari diyagramın kalbinde modüler ve tekrarlanabilir bir katman tasarımı yer alır.",
                        "Girdi gömmeleri önce üç ayrı doğrusal matrisle çarpılarak Sorgu, Anahtar ve Değer vektörlerine dönüştürülür.",
                        "Sorgu ne aradığımızı, Anahtar her konumun ne sunduğunu, Değer ise aktarılacak içerik bilgisini temsil eder.",
                        "Çok başlı dikkat katmanı bu işlemi tek bir uzay yerine birden fazla paralel alt uzayda gerçekleştirir.",
                        "Böylece bir başlık dilbilgisel uyumu takip ederken başka bir başlık uzun menzilli anlamsal referanslara odaklanabilir.",
                        "Dikkat çıktısı hemen bir artık bağlantıyla girdi vektörüne eklenir ve katman normalizasyonuyla ölçeklenir.",
                        "Sonraki aşamada her konuma bağımsız olarak uygulanan iki katmanlı ileri beslemeli ağ doğrusal olmayan dönüşümler ekler.",
                        "En sonda yer alan doğrusal projeksiyon ve softmax katmanı nihai olasılık dağılımını üretir.",
                        "Bu bileşenlerin uyumu, derin ağların hızlı ve kararlı biçimde yakınsamasını garanti altına alır.",
                        "Şimdi bu mimarinin arkasındaki kesin matematiksel formülleri adım adım türetelim.",
                    ],
                },
                {
                    "scene_id": "scene_05_math_core",
                    "title": "Ölçeklenmiş Öz-Dikkat Matematiği",
                    "visual_type": "math_derivation",
                    "equations": math_steps[:2],
                    "key_points": [
                        "QK^T çarpımı tüm token çiftleri arasındaki benzerliği ölçer",
                        "1/sqrt(d_k) ölçeklemesi softmax doyumunu ve gradyan kaybını önler",
                        "Çok başlı birleştirme W^O projeksiyonuyla boyutu korur",
                    ],
                    "visual_notes": "Denklemler terim terim renkli vurgularla yazılır ve ölçekleme faktörü öne çıkarılır.",
                    "sentences": [
                        "Şimdi dikkat mekanizmasının kalbindeki temel denklemi inceleyelim.",
                        "Önce Sorgu matrisi Q ile Anahtar matrisi K'nin devriği çarpılarak tüm konum çiftleri için ham benzerlik skorları elde edilir.",
                        "Ancak gömme boyutu d_k büyüdükçe bu iç çarpımların varyansı da büyür ve softmax fonksiyonunu aşırı uç bölgelere itebilir.",
                        "Bu sorunu çözmek için skorlar d_k'nin kareköküne bölünerek dengeli bir dağılım ve sağlıklı gradyan akışı korunur.",
                        "Ardından uygulanan softmax işlemi her satırı toplamı bire eşit olan dikkat ağırlıklarına dönüştürür.",
                        "Son olarak bu ağırlıklar Değer matrisi V ile çarpılarak her token için bağlamla harmanlanmış yeni vektör hesaplanır.",
                        "İkinci denklemde gördüğümüz gibi çok başlı dikkat, h adet bağımsız başlığın çıktısını yan yana birleştirir.",
                        "Birleştirilmiş vektör öğrenilebilir W^O matrisiyle çarpılarak modelin ana boyutuna geri taşınır.",
                        "Bu zarif matris çarpımları, modern hızlandırıcılarda son derece yüksek verimlilikle çalışır.",
                    ],
                },
                {
                    "scene_id": "scene_06_training",
                    "title": "Eğitim Hedefi ve Optimizasyon",
                    "visual_type": "math_derivation",
                    "equations": math_steps[2:] or math_steps[-1:],
                    "key_points": [
                        "Negatif log-olasılık kaybı doğru çıktı olasılığını maksimize eder",
                        "Öğrenme oranı ısıtması ilk adımlarda sapmayı engeller",
                        "Dropout ve etiket yumuşatma genelleme başarımını artırır",
                    ],
                    "visual_notes": "Kayıp fonksiyonu adım adım açıklanır ve optimizasyon stratejisi listelenir.",
                    "sentences": [
                        "Güçlü bir mimariyi etkili kılan diğer temel unsur ise kararlı eğitim hedefi ve optimizasyon stratejisidir.",
                        "Model parametreleri, veri kümesindeki tüm örnekler boyunca ortalama negatif log-olasılık kaybını en aza indirecek şekilde güncellenir.",
                        "Bu amaç fonksiyonu, modelin doğru hedef token'a yüksek olasılık atamasını doğrudan ödüllendirir.",
                        "Bununla birlikte derin öz-dikkat ağları eğitimin en başında büyük gradyan dalgalanmalarına karşı hassas olabilir.",
                        "Bu nedenle öğrenme oranı ilk birkaç bin adımda doğrusal olarak artırılır ve sonrasında kademeli biçimde azaltılır.",
                        "Ayrıca artık bağlantılardan önce uygulanan dropout ve etiket yumuşatma teknikleri aşırı öğrenmeyi belirgin ölçüde engeller.",
                        "Tüm bu düzenlileştirme adımları sayesinde model görünmeyen test verilerinde yüksek tutarlılık sergiler.",
                        "Şimdi bu tasarımın deneysel sonuçlara nasıl yansıdığına bakalım.",
                    ],
                },
                {
                    "scene_id": "scene_07_results",
                    "title": "Kıyaslama Sonuçları ve Performans",
                    "visual_type": "bar_chart",
                    "metrics": metrics,
                    "key_points": [
                        "Önerilen model önceki LSTM ve evrişimli tabanları belirgin farkla geçer",
                        "Daha yüksek doğruluk daha düşük eğitim hesaplama maliyetiyle elde edilir",
                        "Model ölçeği büyüdükçe kazanımlar tutarlı biçimde devam eder",
                    ],
                    "visual_notes": "Animasyonlu çubuk grafik taban modelleri ve önerilen modeli vurgulu renklerle karşılaştırır.",
                    "sentences": [
                        "Deneysel değerlendirmeler mimari tercihlerin somut etkisini açıkça ortaya koymaktadır.",
                        "Grafikte görüldüğü gibi klasik yinelemeli taban model 24.6 puan seviyesinde kalırken evrişimli yaklaşım 25.2 puana ulaşmaktadır.",
                        "Önerilen yöntemin taban sürümü 27.3 puana sıçrayarak önceki yaklaşımlara belirgin bir fark atar.",
                        "Büyük yapılandırma ise 28.4 puan ile yeni bir en iyi başarım standardı belirler.",
                        "Üstelik bu kalite artışı daha fazla hesaplama pahasına değil, paralelleştirme sayesinde çok daha kısa eğitim süreleriyle kazanılır.",
                        "Ablasyon deneyleri de hem çok başlı sayısının hem de ölçekleme faktörünün bu başarımda kritik rol oynadığını doğrular.",
                        "Şimdi sınırlamaları ve akılda kalması gereken ana dersleri özetleyelim.",
                    ],
                },
                {
                    "scene_id": "scene_08_summary",
                    "title": "Sınırlamalar ve Temel Çıkarımlar",
                    "visual_type": "summary",
                    "key_points": [
                        "Paralel öz-dikkat uzun menzilli bağımlılıkları O(1) derinlikte yakalar",
                        "Karesel O(n^2) karmaşıklık çok uzun dizilerde verimli dikkat varyantlarını motive eder",
                        "Bu mimari çağdaş büyük dil ve çok-kipli modellerin temelini oluşturur",
                    ],
                    "visual_notes": "Özet kartında sınırlamalar ve dört temel çıkarım madde madde belirir.",
                    "sentences": [
                        "Özetlemek gerekirse bu çalışma, sıralı işleme zorunluluğunu ortadan kaldırarak derin öğrenmede yeni bir paradigma başlattı.",
                        "Her yöntemin olduğu gibi burada da önemli bir sınır vardır: standart öz-dikkat maliyeti dizi uzunluğunun karesiyle büyür.",
                        "Bu durum daha sonraki yıllarda seyrek dikkat, doğrusal dikkat ve FlashAttention gibi verimli uzantıların doğmasına ilham verdi.",
                        "Akılda kalması gereken en önemli dersler şunlardır: doğrudan token etkileşimi, çok başlı temsiller ve donanım dostu paralellik.",
                        "Bugün kullandığımız büyük dil modellerinden çok-kipli sistemlere kadar pek çok modern mimari bu ilkelerin üzerinde yükseliyor.",
                        "İzlediğiniz için teşekkür ederiz; bir sonraki makale incelemesinde görüşmek üzere.",
                    ],
                },
            ]

        return [
            {
                "scene_id": "scene_01_title",
                "title": f"{title}: Overview",
                "visual_type": "title_card",
                "key_points": [
                    "Replacing sequential bottlenecks with parallel self-attention",
                    "End-to-end architecture, math intuition, and empirical benchmarks",
                    "Foundational building block of modern foundation models",
                ],
                "visual_notes": "Animated title card with authors, visual motif, and motivating hook.",
                "sentences": [
                    f"Welcome to this visual deep dive into {title}, broken down clearly from intuition to equations.",
                    "In the next few minutes, we will see why traditional sequential models hit a wall and how this paper solves it cleanly.",
                    "We will walk through the end-to-end pipeline, dissect the architecture blocks, derive the core equations, and examine benchmark results.",
                    "Rather than memorizing formulas, our goal is to understand the engineering insight behind every single design choice.",
                    "Let us begin with the core problem that motivated this breakthrough.",
                ],
            },
            {
                "scene_id": "scene_02_problem",
                "title": "Problem & Core Intuition",
                "visual_type": "concept_diagram",
                "diagram": concept_diagram,
                "key_points": [
                    "Recurrent networks process tokens serially and block GPU parallelism",
                    "Long-range signals degrade across extended recurrent chains",
                    "Self-attention connects every token pair in O(1) path length",
                ],
                "visual_notes": "Left-to-right conceptual progression diagram highlights each transition.",
                "sentences": [
                    "Before this paper, sequence modeling relied heavily on recurrent neural networks that read one token at a time.",
                    "Because step t depends on step t minus one, training could not be parallelized across sequence positions on modern hardware.",
                    "Even worse, connecting two distant words required information to survive dozens of sequential updates, causing vanishing gradients.",
                    "The paper's core intuition is remarkably direct: remove recurrence completely and let every token attend directly to every other token.",
                    "With direct pairwise attention, the path length between any two positions drops to a constant single hop.",
                    "Simultaneously, all token interactions become parallel matrix multiplications, unlocking dramatic training speedups and stronger context modeling.",
                    "Let us trace how this idea translates into a complete end-to-end pipeline.",
                ],
            },
            {
                "scene_id": "scene_03_flowchart",
                "title": "End-to-End Methodology Pipeline",
                "visual_type": "flowchart",
                "diagram": flow_diagram,
                "key_points": [
                    "Raw tokens become dense embeddings enriched with positional signals",
                    "Stacked self-attention encoder layers build rich contextual states",
                    "Training optimizes cross-entropy while inference decodes predictions",
                ],
                "visual_notes": "Vertical flowchart animates step by step with directional arrows and node glows.",
                "sentences": [
                    "The overall methodology follows a clean, five-stage processing pipeline.",
                    "First, raw input tokens are converted into dense continuous embeddings in a shared vector space.",
                    "Because parallel attention has no built-in notion of word order, positional encodings are added directly to preserve sequence structure.",
                    "Next, the sequence flows through a stack of identical encoder layers that iteratively refine token representations using global context.",
                    "At the decision stage during training, predictions are compared against ground-truth targets via cross-entropy loss for backpropagation.",
                    "During inference, the same trained stack produces probability distributions over candidate outputs for fast decoding.",
                    "This modular design keeps data flow uniform across every layer and scales cleanly with model depth.",
                    "Now let us zoom inside a single architectural block to inspect each component.",
                ],
            },
            {
                "scene_id": "scene_04_architecture",
                "title": "Model Architecture Deep Dive",
                "visual_type": "architecture",
                "diagram": arch_diagram,
                "key_points": [
                    "Learned linear projections produce Query, Key, and Value tensors",
                    "Multi-head attention captures complementary relational subspaces",
                    "Residual connections and layer normalization stabilize deep stacks",
                ],
                "visual_notes": "Horizontal architecture diagram illuminates blocks sequentially with Q/K/V edge labels.",
                "sentences": [
                    "Looking inside the core architecture reveals a carefully balanced sequence of sublayers.",
                    "Input representations are first projected through three learned weight matrices to form Queries, Keys, and Values.",
                    "Intuitively, a Query asks what information a token needs, a Key advertises what each position offers, and a Value carries the payload.",
                    "Rather than computing attention once, multi-head attention runs several smaller projections in parallel.",
                    "This lets one head track syntactic agreement while another resolves long-distance semantic coreference at the exact same time.",
                    "Each attention output passes through a residual skip connection followed by layer normalization to preserve clean gradient highways.",
                    "Next, a position-wise feed-forward network applies non-linear feature transformations independently at every token.",
                    "Finally, a linear output head and softmax convert hidden vectors into calibrated output probabilities.",
                    "Together, these components deliver both strong representational capacity and reliable optimization at scale.",
                    "Let us now unpack the exact mathematical equations governing this mechanism.",
                ],
            },
            {
                "scene_id": "scene_05_math_core",
                "title": "Scaled Dot-Product & Multi-Head Math",
                "visual_type": "math_derivation",
                "equations": math_steps[:2],
                "key_points": [
                    "QK^T computes pairwise compatibility scores across all positions",
                    "Dividing by sqrt(d_k) keeps softmax gradients well-behaved",
                    "Concatenating parallel heads followed by W^O merges subspaces",
                ],
                "visual_notes": "Equations animate term by term with highlighted scaling factor and projection matrix.",
                "sentences": [
                    "The mathematical heart of the architecture is captured in two remarkably compact equations.",
                    "First, we multiply the Query matrix Q by the transpose of the Key matrix K to score every token-to-token pair.",
                    "When the key dimension d_k is large, raw dot products grow in variance and push softmax into flat regions with tiny gradients.",
                    "Dividing by the square root of d_k counteracts this variance growth and keeps attention weights smooth and trainable.",
                    "Applying softmax turns each row into a normalized probability distribution over all source positions.",
                    "Multiplying these weights by the Value matrix V yields a weighted blend of relevant contextual features.",
                    "In the second equation, multi-head attention concatenates the outputs of h independent attention heads.",
                    "A learned output projection W^O mixes information across heads and maps the tensor back to the model dimension.",
                    "Because every operation reduces to dense matrix multiplication, GPUs execute this math at peak utilization.",
                ],
            },
            {
                "scene_id": "scene_06_training",
                "title": "Training Objective & Optimization",
                "visual_type": "math_derivation",
                "equations": math_steps[2:] or math_steps[-1:],
                "key_points": [
                    "Negative log-likelihood trains calibrated token probabilities",
                    "Learning-rate warmup prevents early gradient instability",
                    "Dropout and label smoothing improve generalization",
                ],
                "visual_notes": "Loss formula animates alongside regularization and warmup schedule notes.",
                "sentences": [
                    "Even the cleanest architecture depends on a disciplined training objective and optimization schedule.",
                    "Model parameters theta are updated to minimize the average negative log-likelihood across all target examples.",
                    "Minimizing this loss directly increases the probability mass assigned to the true target output given its context.",
                    "In practice, deep self-attention layers can experience sharp gradient spikes during the opening steps of training.",
                    "To stabilize optimization, the learning rate ramps up linearly during a warmup phase before decaying inversely with step count.",
                    "Regularization via residual dropout and mild label smoothing prevents overconfidence and improves test-time accuracy.",
                    "Combined with Adam optimization, this recipe reaches strong convergence rapidly and reproducibly.",
                    "Let us examine how these design choices pay off in quantitative benchmarks.",
                ],
            },
            {
                "scene_id": "scene_07_results",
                "title": "Benchmarks & Empirical Results",
                "visual_type": "bar_chart",
                "metrics": metrics,
                "key_points": [
                    "Outperforms prior LSTM and convolutional baselines cleanly",
                    "Achieves stronger quality at a fraction of training compute",
                    "Scales smoothly from base to large model configurations",
                ],
                "visual_notes": "Animated horizontal/vertical bar chart highlights proposed model bar in accent color.",
                "sentences": [
                    "Empirical benchmarks confirm that eliminating recurrence improves both accuracy and efficiency.",
                    "On standard translation evaluations, a strong recurrent LSTM baseline scores 24.6 BLEU while ConvS2S reaches 25.2 BLEU.",
                    "The proposed base model jumps cleanly ahead to 27.3 BLEU while training dramatically faster.",
                    "Scaling up to the large configuration pushes performance further to 28.4 BLEU, setting a clear new benchmark.",
                    "Crucially, these gains are achieved with substantially lower training compute than competing recurrent ensembles.",
                    "Ablation studies further verify that multiple attention heads and proper scaling are essential for peak performance.",
                    "Let us wrap up with key limitations and practical takeaways to remember.",
                ],
            },
            {
                "scene_id": "scene_08_summary",
                "title": "Limitations & Key Takeaways",
                "visual_type": "summary",
                "key_points": [
                    "Parallel self-attention models long-range context in O(1) depth",
                    "Quadratic O(n^2) memory motivates sparse and FlashAttention variants",
                    "Forms the core blueprint behind modern large language and multimodal AI",
                ],
                "visual_notes": "Summary card reveals limitations and four crisp takeaway badges.",
                "sentences": [
                    "To recap, this paper reshaped deep learning by proving that attention alone can outperform recurrent and convolutional sequence models.",
                    "Its main trade-off is quadratic O(n^2) memory and compute scaling with sequence length during full self-attention.",
                    "That limitation sparked a wave of follow-up research including sparse attention, linear approximations, and hardware-aware FlashAttention.",
                    "Three core takeaways stand out: direct pairwise attention, multi-head specialization, and hardware-friendly parallel matrix computation.",
                    "Nearly every modern foundation model across language, vision, and audio builds directly upon these exact principles.",
                    "Thanks for watching, and see you in the next paper breakdown.",
                ],
            },
        ]

    def _compose_sized_narration(
        self,
        sentences: list[str],
        target_words: int,
        lang: Language,
    ) -> str:
        """Assemble fluent narration text tightly matching ``target_words``."""
        filler_pool = (
            [
                "Bu mekanizma sayesinde model hem yerel ayrıntıları hem de küresel bağlamı dengeli biçimde birleştirir.",
                "Özellikle büyük ölçekli deneylerde bu tasarım kararının kararlılık ve hız açısından belirleyici olduğu görülür.",
                "Görsel diyagramda izlediğimiz gibi her katman bir öncekinin ürettiği temsili daha ayırt edici hale getirir.",
                "Bu yaklaşım, karmaşık veri dağılımlarında bile yüksek genelleme kapasitesi sunarak pratik kullanım alanlarını genişletir.",
            ]
            if lang == "tr"
            else [
                "This design allows the model to balance fine-grained local cues with broad global context simultaneously.",
                "Across large-scale benchmarks, this architectural choice proves decisive for both training throughput and stability.",
                "As illustrated on screen, each successive block sharpens the learned representations for downstream prediction.",
                "Consequently, the method generalizes reliably across diverse tasks while keeping implementation clean and modular.",
            ]
        )

        chosen: list[str] = []
        current_words = 0

        for sentence in sentences:
            s_words = len(sentence.split())
            if current_words == 0 or current_words + s_words <= target_words + 6:
                chosen.append(sentence)
                current_words += s_words
            elif current_words < int(target_words * 0.85):
                chosen.append(sentence)
                current_words += s_words
                break
            else:
                break

        # Top up with coherent domain sentences if target duration requires more narration
        filler_idx = 0
        while current_words < int(target_words * 0.92) and filler_idx < 12:
            extra = filler_pool[filler_idx % len(filler_pool)]
            extra_words = len(extra.split())
            if current_words + extra_words > target_words + 14 and current_words >= int(target_words * 0.85):
                break
            chosen.append(extra)
            current_words += extra_words
            filler_idx += 1

        # If a very short target_words was requested, trim gracefully to exact sentence/clause length
        text = " ".join(chosen)
        words = text.split()
        if len(words) > target_words + 10 and target_words >= 12:
            trimmed = " ".join(words[:target_words]).rstrip(",;:-")
            if not trimmed.endswith((".", "!", "?")):
                trimmed += "."
            return trimmed
        return text

    def _build_captions(self, narration: str, count: int = 3) -> list[str]:
        """Split narration into clean, readable on-screen caption segments."""
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", narration.strip()) if s.strip()]
        if not sentences:
            return [narration.strip()]
        if len(sentences) <= count:
            return sentences

        # Group sentences into ``count`` balanced caption chunks
        chunk_size = max(1, (len(sentences) + count - 1) // count)
        captions = [
            " ".join(sentences[i : i + chunk_size])
            for i in range(0, len(sentences), chunk_size)
        ]
        return captions[:count]

    # ------------------------------------------------------------------
    # Free-form text intent handlers (Manim, expand, compress)
    # ------------------------------------------------------------------

    def _is_manim_request(self, lower: str) -> bool:
        return any(
            kw in lower
            for kw in ("manim", "construct(self)", "scene subclass", "manim code", "mobject")
        )

    def _is_compression_request(self, lower: str) -> bool:
        return any(
            kw in lower
            for kw in ("compress", "shorten", "condense", "trim", "kısalt", "sıkıştır", "daralt")
        )

    def _is_expansion_request(self, lower: str) -> bool:
        return any(
            kw in lower
            for kw in ("expand", "elaborate", "lengthen", "genişlet", "uzat", "detaylandır")
        )

    def _extract_target_word_count(self, prompt: str, default: int) -> int:
        match = re.search(
            r"(?:target|around|approximately|approx\.?|about|max|to)\s+(\d{2,4})\s*(?:words|kelime)"
            r"|\b(\d{2,4})\s*(?:words|kelime)\b",
            prompt,
            re.IGNORECASE,
        )
        if match:
            raw = next(g for g in match.groups() if g is not None)
            return max(10, int(raw))
        return default

    def _extract_source_passage(self, prompt: str) -> str:
        """Extract the narration passage to expand/compress from the prompt."""
        for pattern in (
            r"(?is)(?:narration|text|passage|metin|anlatım)\s*:\s*[\"']?(.+?)[\"']?(?:\n\n|\Z)",
            r'"""(.+?)"""',
            r"```(?:\w+)?\n(.+?)\n```",
        ):
            match = re.search(pattern, prompt)
            if match and len(match.group(1).strip().split()) >= 5:
                return match.group(1).strip()
        # Fallback: longest paragraph in the prompt
        paragraphs = [p.strip() for p in prompt.split("\n\n") if p.strip()]
        return max(paragraphs, key=len) if paragraphs else prompt.strip()

    def _compress_narration(self, prompt: str, lang: Language) -> str:
        passage = self._extract_source_passage(prompt)
        words = passage.split()
        default_target = max(12, int(len(words) * 0.65))
        target_words = self._extract_target_word_count(prompt, default=default_target)
        if len(words) <= target_words:
            return passage

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
        kept: list[str] = []
        count = 0
        for sent in sentences:
            sw = len(sent.split())
            if count + sw <= target_words or not kept:
                kept.append(sent)
                count += sw
            else:
                break

        result = " ".join(kept)
        res_words = result.split()
        if len(res_words) > target_words + 4:
            trimmed = " ".join(res_words[:target_words]).rstrip(",;:-")
            if not trimmed.endswith((".", "!", "?")):
                trimmed += "."
            return trimmed
        return result

    def _expand_narration(self, prompt: str, lang: Language) -> str:
        passage = self._extract_source_passage(prompt)
        words = passage.split()
        default_target = max(len(words) + 25, int(len(words) * 1.4))
        target_words = self._extract_target_word_count(prompt, default=default_target)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
        return self._compose_sized_narration(sentences, target_words=target_words, lang=lang)

    def _generate_manim_code(self, prompt: str, lang: Language) -> str:
        """Generate clean, deterministic, AST-safe Manim Scene code."""
        class_match = re.search(r"\bclass\s+([A-Z][A-Za-z0-9_]*)", prompt)
        class_name = class_match.group(1) if class_match else "GeneratedTutorialScene"
        title = self._extract_title(prompt, lang).replace('"', "'")[:64]

        subtitle = (
            "Paralel Öz-Dikkat ve Modüler Temsil"
            if lang == "tr"
            else "Parallel Self-Attention & Modular Representations"
        )
        return (
            "from manim import *\n\n\n"
            f"class {class_name}(Scene):\n"
            '    """Auto-generated deterministic tutorial scene."""\n\n'
            "    def construct(self):\n"
            '        self.camera.background_color = "#0F172A"\n'
            f'        heading = Text("{title}", font_size=34, color="#38BDF8").to_edge(UP, buff=0.6)\n'
            f'        sub = Text("{subtitle}", font_size=22, color="#E2E8F0").next_to(heading, DOWN, buff=0.3)\n'
            '        box_left = RoundedRectangle(width=3.2, height=1.3, corner_radius=0.2, color="#60A5FA")\n'
            '        box_right = RoundedRectangle(width=3.2, height=1.3, corner_radius=0.2, color="#34D399")\n'
            "        box_left.shift(LEFT * 2.8 + DOWN * 0.4)\n"
            "        box_right.shift(RIGHT * 2.8 + DOWN * 0.4)\n"
            '        lbl_left = Text("Input Q, K, V", font_size=22, color=WHITE).move_to(box_left)\n'
            '        lbl_right = Text("Context Output", font_size=22, color=WHITE).move_to(box_right)\n'
            '        arrow = Arrow(box_left.get_right(), box_right.get_left(), buff=0.15, color="#FBBF24")\n'
            "        self.play(FadeIn(heading), FadeIn(sub), run_time=0.8)\n"
            "        self.play(Create(box_left), Write(lbl_left), run_time=0.8)\n"
            "        self.play(GrowArrow(arrow), Create(box_right), Write(lbl_right), run_time=1.0)\n"
            "        self.wait(1.2)\n"
        )

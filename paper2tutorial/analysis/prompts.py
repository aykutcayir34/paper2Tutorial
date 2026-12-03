"""Structured bilingual (TR/EN) prompt builders for paper analysis and storyboarding."""

from __future__ import annotations

from typing import Sequence

from paper2tutorial.models import Language, NarrationMode, PaperAnalysis, SceneSpec


def _language_directive(language: Language) -> str:
    if language == "tr":
        return (
            "Respond entirely in natural, precise academic Turkish (Türkçe). "
            "Keep canonical AI terms/acronyms clear (e.g., Transformer, Self-Attention, LoRA) "
            "while explaining all concepts fluently in Turkish."
        )
    return (
        "Respond entirely in clear, engaging, publication-grade English. "
        "Balance mathematical precision with intuitive, accessible explanations."
    )


def _narration_mode_directive(narration_mode: NarrationMode, language: Language) -> str:
    if narration_mode == "text":
        if language == "tr":
            return (
                "Anlatım modu YALNIZCA YAZILI (sessiz video + ekranda metin). "
                "Her sahne metni ekranda rahat okunacak şekilde kısa, akıcı ve kendi başına "
                "anlaşılır cümlelerden oluşmalıdır."
            )
        return (
            "Narration mode is TEXT-ONLY (silent video with animated on-screen narration). "
            "Write crisp, scannable, self-contained sentences optimized for comfortable on-screen reading."
        )
    if narration_mode == "voice_and_text":
        if language == "tr":
            return (
                "Anlatım modu SESLİ + EKRANDA YAZI. Metin hem sesli okunduğunda doğal akmalı "
                "hem de ekranda alt başlık/caption olarak temiz cümle parçalarına bölünebilmelidir. "
                "Anlatım metninde ham LaTeX sözdizimi kullanma; formülleri anlaşılır şekilde ifade et."
            )
        return (
            "Narration mode is VOICE + ON-SCREEN TEXT. Write natural spoken narration with clean "
            "sentence boundaries that double as crisp on-screen captions. Avoid raw LaTeX tokens "
            "in narration text; verbalize math clearly."
        )
    if language == "tr":
        return (
            "Anlatım modu SESLİ ANLATIM. 3Blue1Brown tarzında sıcak, merak uyandıran ve akıcı "
            "bir konuşma dili kullan. Ham LaTeX komutlarını anlatım metnine yazma; sembolleri "
            "konuşma diliyle sezgisel biçimde açıkla."
        )
    return (
        "Narration mode is VOICEOVER. Use warm, curiosity-driven 3Blue1Brown-style spoken cadence. "
        "Do not put raw LaTeX markup inside narration_text; explain mathematical symbols intuitively."
    )


def build_analysis_prompts(paper_digest: str, language: Language = "tr") -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for structured PaperAnalysis extraction."""
    lang_note = _language_directive(language)

    if language == "tr":
        system_prompt = (
            "Sen 3Blue1Brown ve Distill.pub ekolünden gelen uzman bir yapay zeka araştırmacısı ve "
            "eğitim tasarımcısısın. Görevin, verilen yapay zeka makalesini hem matematiksel titizlikle "
            "hem de yüksek görsel-sezgisel netlikle yapılandırılmış bir PaperAnalysis nesnesine dönüştürmektir.\n\n"
            "Temel ilkeler:\n"
            "1. Matematiksel Titizlik: Ana denklemleri geçerli LaTeX biçiminde çıkar; her denklem için "
            "düz metin karşılığı, sezgisel açıklaması ve vurgulanacak terimleri (highlight_terms) belirt.\n"
            "2. Akış Şeması ve Mimari Graf Yapısı: Hem `flowchart_diagram` (yöntem/algoritma akışı) hem "
            "`architecture_diagram` (model/sistem mimarisi) için geçerli düğümler (nodes), yönlü kenarlar "
            "(edges) ve adım adım vurgu sırası (`highlight_sequence`) üret. Kenarların `source` ve `target` "
            "kimlikleri mutlaka `nodes` içindeki `id` değerleriyle birebir eşleşmelidir.\n"
            "3. Pedagojik Derinlik: Önce problem ve motivasyonu, ardından temel sezgiyi, sonra matematiksel "
            "ve mimari mekanizmayı, en sonda nicel sonuçları ve kısıtları net biçimde kurgula.\n"
            "4. Gerçeğe Sadakat: Makalede olmayan sayısal deney sonucu uydurma; metrikler varsa kesin değerlerle "
            "`benchmark_metrics` listesine ekle.\n"
            f"{lang_note}"
        )
        user_prompt = (
            "Aşağıdaki yapay zeka araştırma makalesini analiz et ve eksiksiz bir `PaperAnalysis` çıkar.\n\n"
            "Özellikle şunları doldur:\n"
            "- `one_line_hook`: İzleyiciyi ilk 10 saniyede yakalayan tek cümlelik güçlü kanca.\n"
            "- `problem_statement`: Mevcut yaklaşımların neden yetersiz kaldığı.\n"
            "- `core_intuition`: Makalenin arkasındaki ana fikir ve geometrik/kavramsal sezgi.\n"
            "- `methodology_steps`: 4-7 maddelik net yöntem adımları.\n"
            "- `flowchart_diagram`: 4-7 düğümlü yöntem akış şeması (node kategorileri: input, process, model, math, output, decision).\n"
            "- `architecture_diagram`: 4-8 düğümlü katmanlı model mimarisi grafı.\n"
            "- `key_equations`: 2-5 adet kritik matematiksel adım (`MathStep`).\n"
            "- `results_summary` ve `benchmark_metrics`: Temel deney bulguları ve kıyaslama metrikleri.\n"
            "- `limitations` ve `key_takeaways`: 2-4 kısıt ve 3-5 akılda kalıcı çıkarım.\n\n"
            f"=== MAKALE ÖZETİ VE İÇERİĞİ ===\n{paper_digest}"
        )
    else:
        system_prompt = (
            "You are an expert AI researcher and visual educator inspired by 3Blue1Brown and Distill.pub. "
            "Your task is to distill an AI research paper into a structured PaperAnalysis object combining "
            "mathematical rigor with deep visual intuition.\n\n"
            "Core principles:\n"
            "1. Mathematical Rigor: Extract core equations in valid LaTeX, along with plain-text equivalents, "
            "intuitive explanations, and key `highlight_terms` for each MathStep.\n"
            "2. Flowchart & Architecture Graph Structure: Populate both `flowchart_diagram` (algorithmic workflow) "
            "and `architecture_diagram` (model/system structure) with clean `nodes`, directed `edges`, and a "
            "step-by-step `highlight_sequence`. Every edge `source` and `target` MUST exactly match a node `id`.\n"
            "3. 3Blue1Brown-Style Pedagogy: Lead with motivation and intuition before formalism, build concepts "
            "layer by layer, and connect formulas directly to visual/geometric meaning.\n"
            "4. Faithfulness: Never fabricate benchmark numbers; extract reported metrics accurately into "
            "`benchmark_metrics` when available.\n"
            f"{lang_note}"
        )
        user_prompt = (
            "Analyze the AI research paper below and produce a complete `PaperAnalysis`.\n\n"
            "Ensure thorough coverage of:\n"
            "- `one_line_hook`: A compelling one-sentence hook to grab attention in the opening seconds.\n"
            "- `problem_statement`: Why existing methods fall short.\n"
            "- `core_intuition`: The central insight and geometric/conceptual intuition.\n"
            "- `methodology_steps`: 4-7 crisp methodological stages.\n"
            "- `flowchart_diagram`: 4-7 node workflow graph (node categories: input, process, model, math, output, decision).\n"
            "- `architecture_diagram`: 4-8 node layered model architecture graph.\n"
            "- `key_equations`: 2-5 key mathematical derivation steps (`MathStep`).\n"
            "- `results_summary` and `benchmark_metrics`: Main experimental findings and benchmark comparisons.\n"
            "- `limitations` and `key_takeaways`: 2-4 honest limitations and 3-5 memorable takeaways.\n\n"
            f"=== PAPER DIGEST ===\n{paper_digest}"
        )

    return system_prompt, user_prompt


def build_storyboard_prompts(
    analysis: PaperAnalysis,
    language: Language,
    narration_mode: NarrationMode,
    scene_blueprint: Sequence[tuple[str, str, float, int]],
    target_total_sec: float,
    min_sec: float,
    max_sec: float,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for Storyboard creation.

    Args:
        analysis: Structured PaperAnalysis object.
        language: Target tutorial language ("tr" or "en").
        narration_mode: One of "voice", "text", "voice_and_text".
        scene_blueprint: Sequence of (scene_id, visual_type, target_narration_sec, target_words).
        target_total_sec: Desired total video duration in seconds.
        min_sec: Minimum allowed total duration in seconds.
        max_sec: Maximum allowed total duration in seconds.
    """
    lang_note = _language_directive(language)
    mode_note = _narration_mode_directive(narration_mode, language)
    blueprint_lines = [
        f"  - {scene_id} | visual_type={visual_type} | target_narration_sec={sec:.1f}s | target_words=~{words} words"
        for scene_id, visual_type, sec, words in scene_blueprint
    ]
    blueprint_block = "\n".join(blueprint_lines)
    total_target_words = sum(words for _, _, _, words in scene_blueprint)
    analysis_json = analysis.model_dump_json(indent=2)

    if language == "tr":
        system_prompt = (
            "Sen 3Blue1Brown kalitesinde teknik eğitim videoları tasarlayan kıdemli bir storyboard yönetmenisin. "
            "Verilen PaperAnalysis içeriğinden, süresi kesin olarak kontrol edilen, görsel açıdan zengin ve "
            "pedagojik akışı kusursuz bir `Storyboard` oluştur.\n\n"
            "Kurallar:\n"
            f"- Toplam video süresi kesinlikle {min_sec:.0f}s ile {max_sec:.0f}s arasında olmalı (hedef: ~{target_total_sec:.0f}s, ~{total_target_words} kelime).\n"
            "- Her sahne için verilen `target_words` hedefine (±%10 içinde) sadık kal.\n"
            "- Sahne sırası: kanca/başlık -> problem & temel sezgi -> akış şeması -> mimari diyagram -> "
            "matematiksel türetim -> deneysel sonuçlar/grafik -> çıkarımlar ve özet.\n"
            "- `flowchart` ve `architecture` sahnelerinde `diagram` alanını doldur; `math_derivation` sahnesinde "
            "`equations` alanını doldur; `bar_chart` sahnesinde `metrics` alanını doldur.\n"
            "- Her sahnede `key_points` (2-4 kısa madde) ve `visual_notes` (Manim animasyon yönlendirmesi) ver.\n"
            f"- {mode_note}\n"
            f"- {lang_note}"
        )
        user_prompt = (
            f"Aşağıdaki `PaperAnalysis` verisini kullanarak tam {len(scene_blueprint)} sahnelik bir `Storyboard` üret.\n\n"
            f"=== SAHNE PLANI VE KELİME BÜTÇESİ ===\n{blueprint_block}\n\n"
            f"=== PAPER ANALYSIS (JSON) ===\n{analysis_json}"
        )
    else:
        system_prompt = (
            "You are a senior technical video storyboard director crafting 3Blue1Brown-caliber AI explainers. "
            "Transform the given PaperAnalysis into a visually cohesive, strictly duration-budgeted `Storyboard`.\n\n"
            "Rules:\n"
            f"- Total video duration MUST stay strictly within {min_sec:.0f}s to {max_sec:.0f}s (target: ~{target_total_sec:.0f}s, ~{total_target_words} words).\n"
            "- Respect each scene's `target_words` budget (stay within ±10%).\n"
            "- Narrative arc: title hook -> problem & core intuition -> workflow flowchart -> system architecture -> "
            "mathematical derivation -> empirical results chart -> takeaways & summary.\n"
            "- Populate `diagram` on `flowchart`/`architecture` scenes, `equations` on `math_derivation` scenes, "
            "and `metrics` on `bar_chart` scenes.\n"
            "- Provide concise `key_points` (2-4 bullets) and actionable `visual_notes` for Manim animation on every scene.\n"
            f"- {mode_note}\n"
            f"- {lang_note}"
        )
        user_prompt = (
            f"Create a {len(scene_blueprint)}-scene `Storyboard` from the `PaperAnalysis` below.\n\n"
            f"=== SCENE BLUEPRINT & WORD BUDGET ===\n{blueprint_block}\n\n"
            f"=== PAPER ANALYSIS (JSON) ===\n{analysis_json}"
        )

    return system_prompt, user_prompt


def build_expand_narration_prompts(
    scene: SceneSpec,
    target_words: int,
    target_duration_sec: float,
    language: Language,
    narration_mode: NarrationMode,
    paper_title: str,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) to expand a scene's narration to meet duration budget."""
    lang_note = _language_directive(language)
    mode_note = _narration_mode_directive(narration_mode, language)

    if language == "tr":
        system_prompt = (
            "Sen bir teknik eğitim anlatım editörüsün. Verilen sahne anlatımını, gereksiz tekrar yapmadan "
            "daha derin sezgisel açıklamalar, somut örnekler ve görsel bağlam ekleyerek genişlet.\n"
            f"{mode_note}\n{lang_note}\n"
            "Yalnızca güncellenmiş anlatım metnini döndür; başlık, markdown kod bloğu veya açıklama ekleme."
        )
        user_prompt = (
            f"Makale: {paper_title}\n"
            f"Sahne ({scene.scene_id} - {scene.visual_type}): {scene.title}\n"
            f"Mevcut kelime sayısı: {scene.word_count}\n"
            f"Hedef kelime sayısı: yaklaşık {target_words} kelime (~{target_duration_sec:.1f} saniye)\n"
            f"Ana noktalar: {', '.join(scene.key_points) if scene.key_points else '-'}\n\n"
            f"Mevcut anlatım:\n{scene.narration_text}\n\n"
            f"Lütfen bu sahnenin anlatımını yaklaşık {target_words} kelime olacak şekilde pedagojik olarak zenginleştir."
        )
    else:
        system_prompt = (
            "You are a technical tutorial script editor. Expand the scene narration by adding deeper "
            "3Blue1Brown-style intuition, concrete mental models, and clear step-by-step reasoning—never filler.\n"
            f"{mode_note}\n{lang_note}\n"
            "Return ONLY the revised narration text with no headings, markdown fences, or commentary."
        )
        user_prompt = (
            f"Paper: {paper_title}\n"
            f"Scene ({scene.scene_id} - {scene.visual_type}): {scene.title}\n"
            f"Current word count: {scene.word_count}\n"
            f"Target word count: approximately {target_words} words (~{target_duration_sec:.1f} seconds)\n"
            f"Key points: {', '.join(scene.key_points) if scene.key_points else '-'}\n\n"
            f"Current narration:\n{scene.narration_text}\n\n"
            f"Please enrich this narration to roughly {target_words} words while keeping it crisp and accurate."
        )

    return system_prompt, user_prompt


def build_compress_narration_prompts(
    scene: SceneSpec,
    target_words: int,
    target_duration_sec: float,
    language: Language,
    narration_mode: NarrationMode,
    paper_title: str,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) to tighten a scene's narration to meet duration budget."""
    lang_note = _language_directive(language)
    mode_note = _narration_mode_directive(narration_mode, language)

    if language == "tr":
        system_prompt = (
            "Sen bir teknik eğitim anlatım editörüsün. Verilen sahne anlatımını temel matematiksel doğruluğu "
            "ve sezgisel netliği koruyarak daha öz ve vurucu hale getir.\n"
            f"{mode_note}\n{lang_note}\n"
            "Yalnızca kısaltılmış anlatım metnini döndür; başlık, markdown kod bloğu veya açıklama ekleme."
        )
        user_prompt = (
            f"Makale: {paper_title}\n"
            f"Sahne ({scene.scene_id} - {scene.visual_type}): {scene.title}\n"
            f"Mevcut kelime sayısı: {scene.word_count}\n"
            f"Hedef kelime sayısı: en fazla ~{target_words} kelime (~{target_duration_sec:.1f} saniye)\n"
            f"Korunacak ana noktalar: {', '.join(scene.key_points) if scene.key_points else '-'}\n\n"
            f"Mevcut anlatım:\n{scene.narration_text}\n\n"
            f"Lütfen bu anlatımı yaklaşık {target_words} kelimeye indirerek sıkılaştır."
        )
    else:
        system_prompt = (
            "You are a technical tutorial script editor. Tighten the scene narration so it stays crisp, "
            "accurate, and engaging while removing redundancy.\n"
            f"{mode_note}\n{lang_note}\n"
            "Return ONLY the tightened narration text with no headings, markdown fences, or commentary."
        )
        user_prompt = (
            f"Paper: {paper_title}\n"
            f"Scene ({scene.scene_id} - {scene.visual_type}): {scene.title}\n"
            f"Current word count: {scene.word_count}\n"
            f"Target word count: approximately {target_words} words (~{target_duration_sec:.1f} seconds)\n"
            f"Key points to preserve: {', '.join(scene.key_points) if scene.key_points else '-'}\n\n"
            f"Current narration:\n{scene.narration_text}\n\n"
            f"Please condense this narration to roughly {target_words} words."
        )

    return system_prompt, user_prompt

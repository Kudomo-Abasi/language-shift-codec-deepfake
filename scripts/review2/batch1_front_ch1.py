# Review 2, items 2, 18 and 20: abstract by chapter, Chapter I reframed around
# language shift, sections 1.5.1 and 1.6 removed.
import re
from pathlib import Path

src = (Path(__file__).resolve().parents[2] / "paper/thesis-humanized.tex").read_text()
old_abs = src[src.index("\\neuabstract{%"):src.index("\\tableofcontents")]

NEW_ABS = r"""\neuabstract{%
\textbf{Chapter I -- Introduction.} Audio deepfake detectors are usually tested on clean speech, yet they are used on telephone calls. This thesis asks whether a detector's robustness to an unseen language, measured on a clean channel, still holds after G.711 A-law telephone compression. The decision rule was fixed before any run.

\textbf{Chapter II -- Literature Review.} Studies of language and accent shift use clean audio, and studies of codec robustness use mostly monolingual read speech, so no study has crossed the two. The review builds a four-cell design whose interaction term measures that crossing.

\textbf{Chapter III -- Methodology.} Real English and German audiobook recordings from MLAAD were paired with synthetic speech from twelve generators present in both languages, giving 2{,}400 test utterances per cell, split by book. Four detectors were trained on English with three seeds each, and every contrast carries a book-level bootstrap interval.

\textbf{Chapter IV -- Findings.} For the primary detector the codec costs $30.8 \pm 6.2$ equal-error-rate points and the unseen language $5.4 \pm 2.5$ points; the interaction is $-9.5 \pm 4.8$ points, so the rule returns NO-GO on every seed, but the across-seed interval $[-21.4, +2.3]$ covers zero and the sign changes with the detector, the split and the training direction. Training with German audio lowers the shifted-cell error by $4.5$ points, while a size-matched control gains nothing.

\textbf{Chapter V -- Discussion.} The firm result is the channel effect: the codec leaves the detector too little operating range for the language shift to cost more. The claims are limited to G.711 A-law, to a language rather than an accent shift, and to sixteen matched English books.

\textbf{Chapter VI -- Conclusion.} Detectors should be evaluated and calibrated on the channel they will be used on, and each robustness figure should state the channel and the language it was measured under.}

"""

EDITS = [
    (old_abs, NEW_ABS),
    # ---- introduction
    ("The deployment setting for audio deepfake detection is overwhelmingly telephonic: fraud, vishing and impersonation arrive through a codec, often from a speaker whose accent the detector's training data did not represent.",
     "The deployment setting for audio deepfake detection is overwhelmingly telephonic: fraud, vishing and impersonation arrive through a codec, often from a speaker whose language the detector's training data did not represent."),
    ("The two lines share an assumption that has not been tested. Accent-shift experiments are run on clean or lightly degraded audio; channel-shift experiments use read speech without an accent design.",
     "The two lines share an assumption that has not been tested. Language- and accent-shift experiments are run on clean or lightly degraded audio; channel-shift experiments use read speech in one language."),
    ("Let a detector be trained on speech from one accent group and one channel. In deployment it meets speech from another accent group, arriving through a telephone codec. Two questions follow, and only the first is asked in the current literature:",
     "Let a detector be trained on speech in one language and on one channel. In deployment it meets speech in another language, arriving through a telephone codec. Two questions follow, and only the first is asked in the current literature:"),
    ("  \\item How much does the accent shift cost? (Asked, repeatedly.)\n  \\item Does the cost of the accent shift depend on the channel the speech",
     "  \\item How much does the language shift cost? (Asked, repeatedly.)\n  \\item Does the cost of the language shift depend on the channel the speech"),
    ("The purpose of this study is to establish whether accent robustness in audio deepfake detection survives channel compression, and to say what follows for the way robustness is measured. It pursues that purpose in three steps. The first measures the interaction between an accent shift and a codec shift on speech that is otherwise identical,",
     "The purpose of this study is to establish whether cross-lingual robustness in audio deepfake detection survives channel compression, and to say what follows for the way robustness is measured. It pursues that purpose in three steps. The first measures the interaction between a language shift and a codec shift on speech that is otherwise identical,"),
    ("The third tests whether the loss is recoverable by training, using accent-matched data and an equally sized control that separates the effect of the accent from the effect of additional audio.",
     "The third tests whether the loss is recoverable by training, using data in the shifted language and an equally sized control that separates the effect of the language from the effect of additional audio."),
    ("  \\item[RQ1] Do accent shift and channel shift interact in audio deepfake",
     "  \\item[RQ1] Do language shift and channel shift interact in audio deepfake"),
    ("  \\item[RQ3] Does accent-aware training recover accuracy on the shifted accent,\n        and if so, is the gain attributable to the accent data rather than to",
     "  \\item[RQ3] Does language-aware training recover accuracy on the shifted language,\n        and if so, is the gain attributable to the language data rather than to"),
    ("  \\item[H1: super-additive.] The codec costs more on shifted-accent speech\n        than on matched-accent speech. Mechanism: the detector's accent\n        adaptation relies",
     "  \\item[H1: super-additive.] The codec costs more on shifted-language speech\n        than on matched-language speech. Mechanism: the detector's language\n        adaptation relies"),
    ("speech, because it saturates the detector: once the channel has taken\n        most of the operating range, the accent cue has little left to cost.",
     "speech, because it saturates the detector: once the channel has taken\n        most of the operating range, the language cue has little left to cost."),
    ("The measured interaction is mapped onto these three worlds by the pre-registered rule (see ``The pre-registered decision rule''). It was written before any run and was not altered afterwards; the deviations that did occur are logged in Appendix C and re-stated in the section ``Deviations from the pre-registration''.",
     "The measured interaction is mapped onto these three worlds by the pre-registered rule (Section \\ref{sec:rule}). It was written before any run and was not altered afterwards; the deviations that did occur are logged in Appendix C and re-stated in Section \\ref{sec:deviations}. The pre-registration used the word \\emph{accent} for this axis. Because the only operationalisation that was run is a change of language, the thesis calls it a \\emph{language shift} throughout, and within-language accent variation is left to future work (Section \\ref{sec:limits})."),
    ("\\emph{Accent fairness.} Published accent penalties are obtained on clean or lightly degraded audio. If the codec absorbs part of that penalty, a fairness gap measured on clean speech is not the gap a telephone user experiences,",
     "\\emph{Language fairness.} Published language and accent penalties are obtained on clean or lightly degraded audio. If the codec absorbs part of that penalty, a fairness gap measured on clean speech is not the gap a telephone user experiences,"),
    ("  \\item A four-cell design that crosses accent shift with channel shift on",
     "  \\item A four-cell design that crosses language shift with channel shift on"),
    ("  \\item A pre-registered gate on accent-aware training, with an equal-size\n        control that separates the effect of the accent data from the effect of",
     "  \\item A pre-registered gate on language-aware training, with an equal-size\n        control that separates the effect of the language data from the effect of"),
    ("Channel compression is G.711 A-law at 8 kHz. The accent axis is operationalised as an unseen language, which is the pre-registered operationalisation and is not the same construct as within-language accent variation.",
     "Channel compression is G.711 A-law at 8 kHz, and every full-scale claim is a claim about that codec. The second axis is an unseen language (German for a detector trained on English). It is the pre-registered operationalisation, and it is not the same construct as accent variation within one language, which this thesis does not measure."),
    ("Finally, the detectors are not anchored to a published ASVspoof score, and the absolute equal error rates are properties of this corpus rather than statements about the field. The threats that follow from these choices, along with those that do not, are treated in full in the section ``Limitations and Threats to Validity''.",
     "Finally, the detectors are not anchored to a published ASVspoof score, and the absolute equal error rates are properties of this corpus rather than statements about the field. The threats that follow from these choices are treated in Section \\ref{sec:limits}."),
]

# item 20: remove 1.5.1 "What this thesis is not" and 1.6 "Definition of Terms"
a = src.index("\\subsection{What this thesis is not}")
b = src.index("\\chapter{Literature Review}")
EDITS.append((src[a:b], ""))

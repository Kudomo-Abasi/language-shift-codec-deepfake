# Review 2: Chapter II and Chapter III.
# Items 2 (language framing), 5 (book counts), 6 (min t-DCF), 9 (tables),
# 12 (calibration metrics), 14 (budgets), 17 (ethics), 19 (captions),
# 21 (metrics figure), 23 (figure width), 24 (links).
from pathlib import Path

src = (Path(__file__).resolve().parents[2] / "paper/thesis-humanized.tex").read_text()

EDITS = [
    # ---------------- Chapter II
    ("an accent- or language-shift experiment built on them tests a partly different hypothesis",
     "a language-shift experiment built on them tests a partly different hypothesis"),
    ("The minimum tandem detection cost function. A cost function that assigns different weights to the error directions and is normalised by a fixed baseline \\citep{kinnunen2018tdcf}. It is the metric that most closely reflects deployment, and it is reported as a secondary metric for every cell.",
     "The minimum tandem detection cost function. A cost function that assigns different weights to the error directions and is normalised by a fixed baseline \\citep{kinnunen2018tdcf}. It is the metric that most closely reflects deployment, and it is reported as a secondary metric for every cell.\n\nCalibration. EER, AUC and the minimum cost are all computed at the best threshold for the data being scored, so none of them says whether a fixed threshold, chosen in advance, still works. The log-likelihood-ratio cost $C_{\\mathrm{llr}}$ and the expected calibration error do say this \\citep{brummer2006cllr}, and Chapter IV reports both."),
    ("Let $\\mathcal{S}$ be a speaker disjoint test set. The speakers are divided into two sets: ones whose accent group is featured in training (matched) and ones whose accent group is not featured (shifted).",
     "Let $\\mathcal{S}$ be a speaker-disjoint test set. The speakers are divided into two sets: those whose language is in the training data (matched, English) and those whose language is not (shifted, German)."),
    ("The accent group is the only difference between the rows. The orange arrows are the two main contrasts, $\\Delta_{\\mathrm{acc}}$ read down the clean column",
     "The language is the designed difference between the rows; the books, and with them the narrators, differ as well. The orange arrows are the two main contrasts, $\\Delta_{\\mathrm{lang}}$ read down the clean column"),
    ("A between-corpus design, with accent results from one paper and channel results from another,",
     "A between-corpus design, with language results from one paper and channel results from another,"),
    ("and the only thing that changes between $A$ and $C$ is the accent group.",
     "and between $A$ and $C$ the designed change is the language."),
    ("$\\Delta_{\\mathrm{acc}}$ is the accent cost on a clean channel, $\\Delta_{\\mathrm{ch}}$ the channel cost with a matched accent, and $\\Delta_{\\mathrm{int}}$ the difference between the accent cost through the codec and the accent cost on the clean channel.",
     "$\\Delta_{\\mathrm{lang}}$ is the language cost on a clean channel, $\\Delta_{\\mathrm{ch}}$ the channel cost in the matched language, and $\\Delta_{\\mathrm{int}}$ the difference between the language cost through the codec and the language cost on the clean channel."),
    ("Under an additive model the accent cost is the same number in both channel conditions:",
     "Under an additive model the language cost is the same number in both channel conditions:"),
    ("An equivalent reading is easier to keep in mind when interpreting the numbers: $\\Delta_{\\mathrm{int}}$ is how much telephone compression changes the accent penalty. A detector with $\\Delta_{\\mathrm{acc}} = 5.38$ points on a clean channel and $\\Delta_{\\mathrm{int}} = -9.53$ points is a detector whose accent penalty through the codec is $-4.15$ points. What that negative penalty physically means depends on what the detector has left. A number that reverses sign is a saturation result, not a claim that the codec makes the detector accent-fair.",
     "An equivalent reading is easier to keep in mind when interpreting the numbers: $\\Delta_{\\mathrm{int}}$ is how much telephone compression changes the language penalty. A detector with $\\Delta_{\\mathrm{lang}} = 5.38$ points on a clean channel and $\\Delta_{\\mathrm{int}} = -9.53$ points is a detector whose language penalty through the codec is $-4.15$ points. A penalty that reverses sign is a saturation result, not a claim that the codec makes the detector fair across languages."),
    ("If $\\Delta_{\\mathrm{int}} \\approx 0$, the two shifts are additive and the literature's existing practice is sound: an accent robustness number measured on clean audio is an accent robustness number, and a channel robustness number measured on one accent group is a channel robustness number, and the two compose.",
     "If $\\Delta_{\\mathrm{int}} \\approx 0$, the two shifts are additive and the literature's existing practice is sound: a language-robustness number measured on clean audio holds on the telephone, a channel-robustness number measured in one language holds in another, and the two compose."),
    ("where the codec masks part of the accent degradation. The threshold is one-sided by construction.",
     "where the codec masks part of the language degradation. The threshold is one-sided by construction."),
    ("Alongside the primary rule, a second question was registered: can accent-aware training recover accuracy on the shifted accent, and does any such boost come from the accent data or from the additional audio that comes with it? The gate is defined on the shifted-accent clean cell:",
     "Alongside the primary rule, a second question was registered: can training on the shifted language recover accuracy on it, and does any such boost come from the language data or from the additional audio that comes with it? The gate is defined on the shifted-language clean cell:"),
    # literature table: no spanning group rows (they became <td colspan> in the reviewer's copy)
    ("\\multicolumn{4}{@{}l}{\\emph{Accent or language varied}} \\\\\n", ""),
    ("\\multicolumn{4}{@{}l}{\\emph{Channel varied}} \\\\\n", ""),
    ("\\multicolumn{4}{@{}l}{\\emph{Other generalisation axes}} \\\\\n", ""),
    ("Study & Axis crossed & Channel condition & Accent condition \\\\",
     "Study & Axis varied & Channel condition & Language or accent \\\\"),
    ("\\caption{What each line varies, over fifteen prior studies.}", "\\caption{Axes varied in prior studies.}"),
    ("Table \\ref{tab:literature} states the gap in a line: every study on either side holds the other axis fixed,",
     "Table \\ref{tab:literature} groups the studies by the axis they vary (language or accent first, then channel, then other axes) and states the gap in a line: every study on either side holds the other axis fixed,"),
    ("\\caption{Reported equal error rates, and the benchmark each was measured on.}", "\\caption{Published EERs by benchmark.}"),
    ("and none reports what a channel change does to an accent effect.", "and none reports what a channel change does to a language or accent effect."),
    # ---------------- Chapter III
    ("The two factors crossed are whether an accent group of the test speaker was included in the training data and whether the utterance is scored on its original waveform or on its codec-transcoded twin.",
     "The two factors crossed are whether the test speaker's language was in the training data and whether the utterance is scored on its original waveform or on its codec-transcoded twin."),
    ("The seven corpora marked \\emph{not run} are recorded because they were evaluated for the design --- the accent corpora are the pre-registered secondary operationalisation (see ``Two accent operationalisations'') --- but no result in this thesis uses them, and none is cited as evidence.",
     "The seven corpora marked \\emph{not run} are recorded because they were considered for the design --- VCTK and L2-ARCTIC are the pre-registered within-language accent operationalisation (Section \\ref{sec:accentop}) --- but no result in this thesis uses them. ASVspoof 5 was not run because its training partition did not fit the compute used here; the ASVspoof 2019 LA anchors stand in for it (Appendix B). Download links for every corpus are in Appendix C."),
    ("\\subsection{Two accent operationalisations}\n\\label{sec:accentop}\n\nMLAAD varies by \\emph{language}, not by accent. Two operationalisations are therefore defined and the primary is reported.\n\nPrimary: language shift. The difference between matched and shifted speakers is whether the speaker's language is included in the training. The matched group holds the English audiobooks not seen in training; the shifted group is every German audiobook, none of which appears in training. This operationalisation is the one the cross-lingual literature uses, and the main result rests on it.\n\nSecondary: English accent shift. VCTK's accent metadata and L2-ARCTIC's L1 backgrounds provide a more specific and more closely matched definition of accent. This operationalisation has not been run, and the reason is stated rather than hidden: it requires a different real-speech corpus, and the time went to the full-scale main run and the pre-registered gate. If the two operationalisations disagreed, that disagreement would itself be a finding --- it would mean the robustness literature's use of ``accent'' is not stable across corpora.",
     "\\subsection{Language shift, and why it is not accent}\n\\label{sec:accentop}\n\nMLAAD varies by \\emph{language}, not by accent, so the second axis of this thesis is a cross-lingual shift. The matched group holds the English audiobooks not seen in training; the shifted group is German audiobooks, none of which appears in training. This is the operationalisation the cross-lingual literature uses \\citep{liu2024accent,kim2026orthogonal}, and every result in this thesis rests on it.\n\nA change of language changes more than pronunciation: it also changes the words, the phone inventory, the prosody and, in this corpus, the books and the narrators. A within-language accent shift, such as English read by speakers of different first languages in VCTK \\citep{veaux2017vctk} or L2-ARCTIC \\citep{zhao2018l2arctic}, would hold all of those fixed except the accent. That operationalisation was pre-registered as secondary and was not run, because it needs a different real-speech corpus paired with matching fakes. The thesis therefore makes no claim about accent; within-language accent is the first item of future work (Section \\ref{sec:limits})."),
    ("training & 50 & 7{,}795 \\\\\nvalidation & 13 & 1{,}200 \\\\\nmatched test & 16 & 2{,}400 \\\\\nshifted test (German) & 192 & 2{,}400 \\\\",
     "training & 50 & 7{,}559--8{,}000 \\\\\nvalidation & 13 & 1{,}200 \\\\\nmatched test & 16 & 2{,}400 \\\\\nshifted test (German) & 192--197 & 2{,}400 \\\\"),
    ("\\noindent\\textit{Note.} Test cells hold 1{,}200 utterances per class; the training set is capped at 4{,}000 per class.",
     "\\noindent\\textit{Note.} Test cells hold 1{,}200 utterances per class; the training set is capped at 4{,}000 per class. The English book split is fixed at seed 0. The 1{,}200 German utterances per class are drawn again for each seed, so the shifted cell covers 192, 197 and 194 books for seeds 0, 1 and 2, and the training set holds 7{,}795, 7{,}559 and 8{,}000 utterances. No book and no utterance appears in both a training set and a test cell for any seed (checked by \\texttt{scripts/review2/composition.py})."),
    ("The asymmetry in the last row is the point of the earlier warning: 192 German books supply the same 2{,}400 utterances that 16 English books supply,",
     "The asymmetry in the last row is the point of the earlier warning: 192 to 197 German books supply the same 2{,}400 utterances that 16 English books supply,"),
    ("\\includegraphics[width=0.86\\linewidth]{../figures/fig-corpus.pdf}\n\\caption{How the study group is built, from the public releases to the four cells.}",
     "\\includegraphics[width=\\linewidth]{../figures/fig-corpus.pdf}\n\\caption{Construction of the paired corpus.}"),
    ("Primary codec: G.711 A-law \\citep{itu1988g711}. Secondary codecs: G.711 $\\mu$-law and Opus at 16 kHz. The secondary codecs were tested at pilot scale only (see ``Stability across architectures and codecs'') and there is no full-scale claim on them.",
     "Primary codec: G.711 A-law \\citep{itu1988g711}. Secondary codecs: G.711 $\\mu$-law and Opus at 16 kHz. The secondary codecs were scored with the full-scale checkpoints on the reduced corpus (Section \\ref{sec:codecstab}); every full-scale claim in this thesis is a claim about G.711 A-law."),
    ("AASIST & spectro-temporal graph & 297k & failed instrument check \\\\",
     "AASIST & spectro-temporal graph & 297k & failed check; unconverged, 1 seed \\\\"),
    ("Table \\ref{tab:hyper} lists the configuration. All detectors share it apart from the learning rate, $1\\times10^{-4}$ for the primary detector and $1\\times10^{-3}$ for the two secondaries, so a difference between detectors cannot be attributed to tuning. Log-mel features come from a content-addressed cache, and the model standardises each utterance before feeding it to the network. MelCNN, LCNN and RawNet2 were run on seeds 0, 1 and 2; AASIST was run on seed 0 only. Every run keeps its exact configuration next to its checkpoint.",
     "Table \\ref{tab:hyper} lists the configuration that every full-scale MLAAD run shares, and Table \\ref{tab:budgets} lists, run family by run family, what each detector was actually given and how long it trained. Every full-scale run used a learning rate of $1\\times10^{-4}$; the $1\\times10^{-3}$ rate belongs to the MLAAD-tiny pilot and to the ASVspoof 2019 LA checks only. (Earlier drafts stated $1\\times10^{-3}$ for the two secondary detectors at full scale; the recorded configurations show $1\\times10^{-4}$, and they are what is reported here.) MelCNN reads cached log-mel features and standardises each utterance's log-mel matrix to zero mean and unit variance. LCNN, RawNet2 and AASIST read the waveform, scaled so that its peak is one; LCNN computes its spectrogram inside the network. MelCNN, LCNN and RawNet2 were run on seeds 0, 1 and 2; AASIST was run on seed 0 only. Every run keeps its exact configuration next to its checkpoint."),
    ("Optimiser & AdamW \\\\\nLearning rate (primary) & $1\\times10^{-4}$ \\\\\nLearning rate (secondaries) & $1\\times10^{-3}$ \\\\\nWeight decay & $1\\times10^{-4}$ \\\\",
     "Optimiser & AdamW, cosine schedule over the epoch budget \\\\\nLearning rate & $1\\times10^{-4}$ (all detectors) \\\\\nWeight decay & $1\\times10^{-4}$ \\\\\nGradient clipping & norm 5.0 \\\\\nAugmentation & none \\\\"),
    ("\\caption{Training and evaluation configuration, identical across detectors except for the learning rate.}",
     "\\caption{Shared configuration of the full-scale runs.}"),
]

BUDGETS = r"""
\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}p{2.6cm}p{1.7cm}cccccp{3.6cm}@{}}
\toprule
Run family & Detector & seeds & LR & batch & max ep. & aug. & epochs run (best epoch) \\
\midrule
MLAAD full scale & MelCNN & 3 & $10^{-4}$ & 64 & 40 & no & 25 (17), 35 (27), 19 (11) \\
 & LCNN & 3 & $10^{-4}$ & 64 & 40 & no & 21 (13), 31 (23), 30 (22) \\
 & RawNet2 & 3 & $10^{-4}$ & 64 & 40 & no & 26 (18), 28 (20), 31 (23) \\
 & AASIST & 1 & $10^{-4}$ & 64 & 40 & no & 20 (12) \\
Gate, plain arm & MelCNN & 3 & $10^{-4}$ & 64 & 40 & no & 25 (17), 35 (27), 28 (20) \\
Gate, size match & MelCNN & 3 & $10^{-4}$ & 64 & 40 & no & 22 (14), 40 (37), 28 (20) \\
Gate, language arm & MelCNN & 3 & $10^{-4}$ & 64 & 40 & no & 25 (17), 35 (27), 30 (22) \\
MLAAD-tiny pilot & all four & 1--3 & $10^{-3}$ & 16 & 20 & no & recorded per run \\
ASVspoof 2019 LA & AASIST & 1 & $10^{-3}$ & 32 & 100 & light RawBoost & 100 (no early stop) \\
 & LCNN & 1 & $10^{-3}$ & 32 & 30 & light RawBoost & 30 \\
 & RawNet2 & 1 & $10^{-3}$ & 32 & 30 & light RawBoost & 23 \\
 & MelCNN & 1 & $10^{-3}$ & 32 & 30 & no & 23 \\
 & wav2vec2 (reduced) & 1 & $10^{-4}$ & 4 & 3 & light RawBoost & 3 \\
\bottomrule
\end{tabular}
\caption{Training budgets by run family.}
\label{tab:budgets}
\end{table}

\noindent\textit{Note.} Read from each run's recorded \texttt{config.json} and \texttt{metrics.json}. Early stopping uses validation EER with patience 8 (full scale and gate). The size-matched arm's seed 1 used all 40 epochs without stopping early. AASIST is the only detector that did not converge on MLAAD: its best validation EER was 36.8\%, against 0.5--2.5\% for LCNN and MelCNN and 21.7--38.8\% for RawNet2.

"""

EDITS.append(("\\FloatBarrier\n\n\\subsection{Run matrix}", BUDGETS + "\\FloatBarrier\n\n\\subsection{Run matrix}"))

EDITS += [
    ("Four-cell, full scale & 4 & 0--2 (AASIST 0) & 1 & \\texttt{results/pilot/} \\\\\nCodec sweep, pilot & 1 & 2 & 3 codecs & \\texttt{results/pilot/} \\\\",
     "Four-cell, full scale & 4 & 0--2 (AASIST 0) & 1 & \\texttt{results/pilot/} \\\\\nCodec sweep, pilot & 1 & 2 & 3 codecs & \\texttt{results/pilot/} \\\\\nCodec sweep, review 2 & 2 & 0--2 & 3 codecs & \\texttt{results/review2/} \\\\"),
    ("\\includegraphics[width=\\linewidth]{../figures/fig-pipeline.pdf}\n\\caption{The evaluation path.}",
     "\\includegraphics[width=0.9\\linewidth]{../figures/fig-pipeline.pdf}\n\\caption{The evaluation path.}"),
]

METRICS_OLD = src[src.index("\\subsection{Metrics}\n\\label{sec:metricsdef}"):src.index("\\subsection{Speaker-level cluster bootstrap}")]
METRICS_NEW = r"""\subsection{Metrics}
\label{sec:metricsdef}

\begin{description}[leftmargin=1.4em,style=nextline]
  \item[EER] The operating point where the false-acceptance and false-rejection rates are equal, given as a percentage. Primary metric; gates the decision.
  \item[AUC] Area under the ROC curve. Reported per cell; never gates.
  \item[min t-DCF] A simplified, normalised minimum detection cost in the
        style of the tandem cost of \citet{kinnunen2018tdcf}. Reported per
        cell; never gates.
  \item[Calibration] $C_{\mathrm{llr}}$, its minimum after monotone
        recalibration, the expected calibration error and the error rates at
        fixed thresholds, computed from per-utterance scores (Section \ref{sec:calibration}).
\end{description}

The cost function needs a word, because its values in Chapter IV exceed one in some cells and a minimum normalised cost should not. With the spoof class as the detected class, the implementation weighs a missed spoof by $c_1 = 0.05$ and a bona fide utterance flagged as spoof by $c_2 = 10 \times 0.95 = 9.5$, and normalises by the smaller weight, so
\begin{equation}
  C(\tau) = \frac{c_1 P_{\mathrm{miss}}(\tau) + c_2 P_{\mathrm{fa}}(\tau)}{\min(c_1, c_2)} = P_{\mathrm{miss}}(\tau) + 190\, P_{\mathrm{fa}}(\tau),
\end{equation}
and the reported value is the minimum over thresholds $\tau$. A system that flags nothing has $P_{\mathrm{miss}} = 1$ and $P_{\mathrm{fa}} = 0$, so its cost is exactly 1, and the true minimum can never exceed 1. The sweep as shipped started with the highest-scoring group of utterances already flagged and never evaluated the flag-nothing point. In the codec cells many bona fide utterances score at the ceiling of 1.0 together with the spoofs, so even the first point evaluated carries false alarms, and at 190 times their rate the cost passes 1: MelCNN's reported 1.744 in cell $B$ is this artefact. The correct value is $\min(\text{reported}, 1)$. The code now includes the trivial point and a test guards it; every min t-DCF in this thesis is the corrected value. A value of exactly 1 means the detector does no better, at this cost ratio, than accepting every utterance.

Figure \ref{fig:metricsall} shows all three metrics for every detector and cell.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.92\linewidth]{../figures/fig-metrics-by-model.png}
\caption{EER, AUC and corrected min t-DCF per cell and detector.}
\label{fig:metricsall}
\end{figure}

\noindent\textit{Note.} Mean and standard deviation over three seeds; AASIST (hollow) ran one seed and did not converge. Cells: $A$ matched, clean; $B$ matched, G.711; $C$ shifted, clean; $D$ shifted, G.711.

"""
EDITS.append((METRICS_OLD, METRICS_NEW))

EDITS += [
    ("The number of clusters the interval can draw on is 16 matched books and 192 German books, and the consequences of that asymmetry are reported in Chapter IV.",
     "The number of clusters the interval can draw on is 16 matched books and 192--197 German books, and the consequences of that asymmetry are reported in Chapter IV. Because a single interval per seed says nothing about the spread between seeds, Chapter IV also pools the three seeds (Section \\ref{sec:inference})."),
    ("  \\item \\textbf{The secondary accent operationalisation has not been run.}\n        VCTK/L2-ARCTIC remains outstanding. The section ``Limitations and Threats to Validity'' treats this as a limitation, not as a pending task.",
     "  \\item \\textbf{The within-language accent operationalisation has not been run.}\n        VCTK/L2-ARCTIC remains outstanding, so the thesis reports a language shift and makes no accent claim (Section \\ref{sec:accentop})."),
    ("        the section ``The secondary gate: does training on the shifted accent help?''.",
     "        Section \\ref{sec:gate2}."),
]

ETHICS = r"""
\subsection{Ethics, licensing and threat model}
\label{sec:ethics}

No person was recorded for this thesis and no personal data were collected. MLAAD is released under CC-BY-NC-4.0 behind a gated download, so its audio is used for non-commercial research only and is not redistributed; the release that accompanies this thesis carries file lists, checksums and scores, never audio (Appendix C). ASVspoof 2019 LA is used under its own licence for the anchor runs only.

The detectors are research instruments. The threat model is an attacker who places synthetic speech in a telephone call and a defender who scores the call after G.711 compression; the attacker is not assumed to know the detector. Under that model a detector chosen on clean speech fails in a predictable direction, flagging most real callers once the codec is applied (Section \ref{sec:calibration}), and that is the harm this thesis warns against. Nothing here is a deployable detector, and the thesis states no score at which a call should be trusted. All scoring, including the demonstration service, runs on the local machine, so no audio leaves it.

"""
EDITS.append(("%==========================================================================\n\n\\subsection{Deviations from the pre-registration}",
              ETHICS + "%==========================================================================\n\n\\subsection{Deviations from the pre-registration}"))

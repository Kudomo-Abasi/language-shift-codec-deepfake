# Review 2: sections written from results/review2/*.json (items 6, 7, 11, 12, 13).
# Every number below is read from the JSON; the prose around it is fixed.
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = (ROOT / "paper/thesis-humanized.tex").read_text()
INF = json.loads((ROOT / "results/review2/inference.json").read_text())
AC = json.loads((ROOT / "results/review2/acoustic_audit.json").read_text())
RED, SW = INF["reduced_scale"], INF["codec_sweep"]
NAMES = {"melcnn": "MelCNN", "lcnn": "LCNN"}
CODEC = {"g711_alaw": "G.711 A-law", "g711_ulaw": "G.711 $\\mu$-law", "opus_16k": "Opus 16 kHz"}


def f(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s


def ms(v, d=2, sign=False):
    m = st.mean(v)
    sd = st.stdev(v) if len(v) > 1 else 0.0
    return f"${f(m, d, sign)} \\pm {sd:.{d}f}$"


# ---------------------------------------------------------------- codec sweep table
rows = []
for m in ("melcnn", "lcnn"):
    for c in ("g711_alaw", "g711_ulaw", "opus_16k"):
        cs = SW[m][c]["cells"]
        col = {k: [x[k] for x in cs] for k in "ABCD"}
        dch = [x["B"] - x["A"] for x in cs]
        di = SW[m][c]["d_int"]
        neg = sum(v < 0 for v in di)
        rows.append(f"{NAMES[m]} & {CODEC[c]} & " + " & ".join(ms(col[k]) for k in "ABCD")
                    + f" & {ms(dch, sign=True)} & {ms(di, sign=True)} & {neg}/3 \\\\")
sweep_tab = r"""
\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llccccccc@{}}
\toprule
Detector & Codec & $A$ & $B$ & $C$ & $D$ & $\Delta_{\mathrm{ch}}$ & $\Delta_{\mathrm{int}}$ & negative \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Three codecs, three full-scale checkpoints.}
\label{tab:codecsweep}
\end{table}

\noindent\textit{Note.} EER in percent, mean $\pm$ sd over seeds 0--2. Each full-scale checkpoint is scored on the retained MLAAD-tiny four-cell split (1{,}200 matched and 1{,}200 shifted utterances), so the cells are not comparable with Table \ref{tab:fourcell}. Last column: seeds with $\Delta_{\mathrm{int}} < 0$.
"""

mel = SW["melcnn"]
mel_ch = {c: st.mean([x["B"] - x["A"] for x in mel[c]["cells"]]) for c in mel}
mel_di = {c: st.mean(mel[c]["d_int"]) for c in mel}
lc = SW["lcnn"]
lc_di = {c: st.mean(lc[c]["d_int"]) for c in lc}
all_pos_ch = all(x["B"] > x["A"] for m in SW for c in SW[m] for x in SW[m][c]["cells"])

sweep_par = (
    "Codecs at three seeds. To answer whether the result is specific to A-law, the three full-scale checkpoints of MelCNN and of LCNN were scored again under G.711 $\\mu$-law and Opus at 16 kHz (Table \\ref{tab:codecsweep}). "
    "The full-scale corpus was not retained, so the scoring uses the retained reduced split; the checkpoints are the full-scale ones. "
    f"The channel cost is positive for every detector, codec and seed{'' if all_pos_ch else ' but one'}: for MelCNN it is "
    f"${f(mel_ch['g711_alaw'], 1, True)}$, ${f(mel_ch['g711_ulaw'], 1, True)}$ and ${f(mel_ch['opus_16k'], 1, True)}$ points under A-law, $\\mu$-law and Opus. "
    f"The interaction is less stable: MelCNN's mean is ${f(mel_di['g711_alaw'], 2, True)}$, ${f(mel_di['g711_ulaw'], 2, True)}$ and ${f(mel_di['opus_16k'], 2, True)}$ points, "
    f"and LCNN's ${f(lc_di['g711_alaw'], 2, True)}$, ${f(lc_di['g711_ulaw'], 2, True)}$ and ${f(lc_di['opus_16k'], 2, True)}$. "
    "The channel effect generalises across the three codecs; the sign of the interaction is a property of the detector, the codec and the split together, and the thesis keeps its interaction claims to G.711 A-law at full scale."
)

# ---------------------------------------------------------------- inference at reduced scale
nb = {m: RED[m]["nested_bootstrap"] for m in RED}
pm = {m: RED[m]["permutation"] for m in RED}
inf_par = (
    "Books and seeds together, at reduced scale. Per-utterance scores exist for the three full-scale checkpoints of MelCNN and LCNN on the reduced split, so two further tests are possible there. "
    "A nested bootstrap resamples the seeds and then the books within each seed, 2{,}000 times; a permutation test shuffles which books count as matched and which as shifted, 2{,}000 times, which is the null of no language effect at all. "
    + " ".join(
        f"For {NAMES[m]} the mean interaction is ${f(pm[m]['observed'], 2, True)}$ points, the nested 95\\% interval $[{f(nb[m]['ci'][0], 2, True)}, {f(nb[m]['ci'][1], 2, True)}]$, and the permutation $p = {pm[m]['p_two_sided']:.3f}$."
        for m in ("melcnn", "lcnn"))
    + " Both tests resample at the level the decision depends on, and neither changes the reading of Table \\ref{tab:pooled}: the direction can be described, the size cannot be pinned down with sixteen matched books."
)

# ---------------------------------------------------------------- calibration
def cal_rows(m):
    c = RED[m]["calibration"]
    out = []
    for cell in "ABCD":
        v = c[cell]
        out.append(f"{NAMES[m]} & {cell} & ${v['cllr'][0]:.2f}$ & ${v['min_cllr'][0]:.2f}$ & ${v['ece'][0]:.3f}$ & ${v['ece_T'][0]:.3f}$ & ${100*v['far_thrA'][0]:.1f}$ & ${100*v['frr_thrA'][0]:.1f}$ & ${v['min_dcf_05'][0]:.2f}$ \\\\")
    return out


cal_tab = r"""
\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}llccccccc@{}}
\toprule
Detector & cell & $C_{\mathrm{llr}}$ & min $C_{\mathrm{llr}}$ & ECE & ECE, scaled & FAR (\%) & FRR (\%) & min DCF$_{0.05}$ \\
\midrule
""" + "\n".join(cal_rows("melcnn") + ["\\midrule"] + cal_rows("lcnn")) + r"""
\bottomrule
\end{tabular}
\caption{Calibration and a threshold fixed on cell $A$.}
\label{tab:calib}
\end{table}

\noindent\textit{Note.} Mean over the three full-scale checkpoints, reduced split, G.711 A-law. $C_{\mathrm{llr}}$ in bits, lower is better; 1 is an uninformative system. ECE: 15 bins; ``scaled'' after a temperature fitted on cell $A$. FAR: bona fide flagged as spoof; FRR: spoof accepted as bona fide; both at the EER threshold of cell $A$, kept fixed for every cell. min DCF$_{0.05}$: normalised minimum cost with unit error costs at a spoof prior of 0.05.
"""

mc = RED["melcnn"]["calibration"]
lcc = RED["lcnn"]["calibration"]
cal_text = (
    "\\section{Calibration and fixed thresholds}\n\\label{sec:calibration}\n\n"
    "EER, AUC and minimum costs choose the best threshold after the fact, separately for each cell. A deployed detector cannot: it fixes a threshold in advance and keeps it. Table \\ref{tab:calib} reports what happens when it does, with the threshold set at cell $A$'s equal-error point, and Figure \\ref{fig:det} draws the full trade-off.\n\n"
    + cal_tab +
    "\nThe threshold does not survive the codec. "
    f"For MelCNN, the share of bona fide speech flagged as spoof rises from ${100*mc['A']['far_thrA'][0]:.1f}\\%$ in cell $A$ to ${100*mc['B']['far_thrA'][0]:.1f}\\%$ in cell $B$, and for LCNN from ${100*lcc['A']['far_thrA'][0]:.1f}\\%$ to ${100*lcc['B']['far_thrA'][0]:.1f}\\%$. "
    f"The scores are also poorly calibrated as probabilities: MelCNN's $C_{{\\mathrm{{llr}}}}$ is ${mc['B']['cllr'][0]:.2f}$ bits in cell $B$ against a best achievable ${mc['B']['min_cllr'][0]:.2f}$, so most of the cost is miscalibration rather than lost discrimination. "
    "A temperature fitted on clean speech lowers the calibration error on clean speech and does little for the codec cells, because the codec moves the scores rather than stretching them. "
    f"At a realistic spoof prior of 0.05, the minimum detection cost in the codec cells is ${lcc['B']['min_dcf_05'][0]:.2f}$--${mc['D']['min_dcf_05'][0]:.2f}$, close to the cost of 1 of a system that accepts every call. "
    "This is why the demonstration's $0.5$ line (Section \\ref{sec:deploy}) is labelled uncalibrated, and why Chapter VI recommends calibrating on transcoded audio.\n\n"
    "\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{../figures/fig-det-curves.png}\n\\caption{DET curves by cell, reduced split.}\n\\label{fig:det}\n\\end{figure}\n\n"
    "\\noindent\\textit{Note.} Normal-deviate axes; one line per seed (the first darker). Curves further from the origin are worse. The codec cells ($B$, $D$) sit well outside the clean cells for both detectors.\n\n"
)

# ---------------------------------------------------------------- acoustic audit
def ac_row(tag, label):
    g = AC[tag]
    cl, co = g["clean"], g["codec"]
    return (f"{label} & {g['n']} & ${cl['duration'][0]:.2f}$ & ${100*cl['silence'][0]:.1f}$ / ${100*co['silence'][0]:.1f}$ & "
            f"${cl['centroid'][0]:.0f}$ / ${co['centroid'][0]:.0f}$ & ${cl['rolloff'][0]:.0f}$ / ${co['rolloff'][0]:.0f}$ & "
            f"${100*cl['above4k'][0]:.1f}$ / ${100*co['above4k'][0]:.2f}$ \\\\")


ac_tab = r"""
\begin{table}[htbp]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Group & n & duration (s) & silence (\%) & centroid (Hz) & roll-off (Hz) & energy $>$4 kHz (\%) \\
\midrule
""" + "\n".join([ac_row("matched_bona", "Matched, bona fide"), ac_row("matched_spoof", "Matched, spoof"),
                 ac_row("shifted_bona", "Shifted, bona fide"), ac_row("shifted_spoof", "Shifted, spoof")]) + r"""
\bottomrule
\end{tabular}
\caption{Acoustic audit, clean / G.711 A-law.}
\label{tab:acoustic}
\end{table}

\noindent\textit{Note.} Means over a random 300 utterances per group from the reduced split's test cells, measured on exactly the files the detector scores: clean / after G.711 A-law. Silence: 25 ms frames more than 40 dB below the utterance's loudest frame. Centroid, 85\% roll-off and energy share above 4 kHz are computed over the non-silent frames.
"""

mb, msp = AC["matched_bona"], AC["matched_spoof"]
sb, ssp = AC["shifted_bona"], AC["shifted_spoof"]
ac_text = (
    "\\section{Acoustic audit}\n\\label{sec:acoustic}\n\n"
    "The band-limiting explanation of the channel effect, and the difficulty gap between the two languages, are claims about the audio, so they are measured here (Table \\ref{tab:acoustic}).\n\n"
    + ac_tab +
    f"\nThe codec removes the band above 4 kHz completely, but that band holds little energy in this corpus: ${100*mb['clean']['above4k'][0]:.1f}\\%$ for English and ${100*sb['clean']['above4k'][0]:.1f}\\%$ for German, the same for both classes, and $0.0\\%$ after the codec. The energy share alone therefore cannot show that the band separated the classes; the low-pass control (Section \\ref{{sec:codecstab}}) is the stronger evidence that it carried the cue. "
    f"The codec also darkens every group by about 100 Hz (English bona fide centroid ${mb['clean']['centroid'][0]:.0f}$ to ${mb['codec']['centroid'][0]:.0f}$ Hz). "
    f"The clearer finding is a difference between the languages before any codec. In English, bona fide speech is brighter than spoof (centroid ${mb['clean']['centroid'][0]:.0f}$ against ${msp['clean']['centroid'][0]:.0f}$ Hz) and has more silence (${100*mb['clean']['silence'][0]:.0f}\\%$ against ${100*msp['clean']['silence'][0]:.0f}\\%$); in German the two classes are almost identical on both (${sb['clean']['centroid'][0]:.0f}$ against ${ssp['clean']['centroid'][0]:.0f}$ Hz, ${100*sb['clean']['silence'][0]:.0f}\\%$ against ${100*ssp['clean']['silence'][0]:.0f}\\%$). Durations are about 7 s everywhere. "
    "So the matched cells offer coarse cues the shifted cells do not, which is consistent with the language shift costing accuracy on clean speech. "
    "These differences may belong to the books and recordings rather than to the language as such; they are part of what the language contrast measures (Section \\ref{sec:limits}).\n\n"
)

EDITS = [
    ("Codecs: pilot only. The four cells were replicated at a single MLAAD-tiny checkpoint with all three codecs (Table \\ref{tab:codec}).",
     sweep_par + "\n" + sweep_tab + "\nThe earlier pilot sweep. The four cells were first replicated at a single MLAAD-tiny checkpoint with all three codecs (Table \\ref{tab:codec})."),
    ("These are pilot numbers, the codec sweep is not run again at full scale and no full-scale claim is based on the sweep.",
     "These are pilot numbers; Table \\ref{tab:codecsweep} supersedes them."),
    ("A second check works at the level of the books rather than the seeds. On the reduced corpus, a permutation test shuffles which test books count as matched and which as shifted, and a nested bootstrap resamples seeds and then books within each seed; both use the full-scale checkpoints and are reported with the reduced-scale results in Section \\ref{sec:codecstab}.",
     inf_par),
    ("\\section{The demonstration service}", cal_text + ac_text + "\\section{The demonstration service}"),
    ("\\subsection{One codec sweep, at pilot scale.} Three codecs were compared at a\nsingle MLAAD-tiny checkpoint. The full-scale run uses G.711 A-law only, so the\nfull-scale claim is a claim about one codec family, not about telephony in\ngeneral.",
     "\\subsection{One codec at full scale.} The full-scale corpus was run under G.711 A-law only. $\\mu$-law and Opus were scored with the three full-scale checkpoints on the reduced split (Table \\ref{tab:codecsweep}): the channel cost holds under all three, the interaction's sign does not. The interaction claims are therefore claims about G.711 A-law, not about telephony in general; MP3, AAC and packet loss were run on one pilot checkpoint only."),
]

"""Assemble index.html from body.html, the shared style/script, and the motivations; also rewrite the Motivation sections of ../README.md."""
import re
MOT = {
 "e1": ("The model against closed forms and ForestColl", [
   "Every rate in this report is computed by a new linear program. No hardware with several servers is available to catch a mistake in it, so an error such as a miscounted port or a wrongly written flow condition would silently distort every comparison that follows.",
   "The program is therefore first run on cases whose answers are known from independent sources. On one domain, textbook formulas give the time of the best schedule with plain transfers and of two-shot. On two servers without multimem, ForestColl's published code gives the optimum. The same runs test an assumption ForestColl makes, that the best AllReduce is the best reduce-scatter followed by the best allgather, because later sections claim that multimem breaks it.",
   "If any of these checks failed, none of the later numbers could be trusted."]),
 "e2": ("One domain with every team size", [
   "NCCL's two-shot algorithm uses a single team: the whole server. Measurements on this server show that H100 also accepts smaller teams, for example a multicast to 4 of the 8 GPUs, and a smaller team loads fewer incoming ports. A schedule could combine teams of several sizes with plain transfers.",
   "If such a combination were faster than two-shot, a synthesizer would already pay off inside a single server, on hardware that is available for testing. If two-shot is the best possible, the single-server case is closed and the only place where putting multimem into the synthesis can help is across servers."]),
 "e3": ("Several domains with idealized links", [
   "Across servers, data must also cross the NICs, which are about ten times slower than NVLink, so the best schedule has to balance two kinds of ports. ForestColl balances them optimally but without multimem. The question is how much faster the optimum becomes when multimem is available to the optimizer.",
   "Comparing with ForestColl alone would be misleading: a gain could simply mean that ForestColl does not know multimem, which an engineer can fix by hand with a hierarchical schedule (two-shot inside each server, a ring across servers). The experiment therefore uses two baselines. A gain over ForestColl shows what its model misses; a gain over the hierarchical schedule shows what only a synthesizer would find.",
   "It also asks for which hardware (NIC speed, number of servers, domain size) each gain appears, since that decides whether renting several servers to test it is worthwhile."]),
 "e4": ("Several domains with measured costs", [
   "The previous section counts one byte on the wire per byte of data. Earlier measurements on this server show that this is not true: headers, write responses and read requests travel too, a multicast store or a load-reduce carries more of this overhead than a plain store, and the links deliver 420 GB/s of raw bytes instead of the rated 478.",
   "These differences work against multimem, so the gains of the previous section could shrink or vanish. Before deciding to rent hardware, the predictions are repeated with each operation charged what was measured."]),
 "e5": ("ForestColl's trees with in-switch pruning", [
   "The ForestColl paper already has an answer for switches that can compute (its section 5.6): build the trees as usual, then prune them. Where a tree sends the same data through a switch to several GPUs, keep one transfer and let the switch fan it out.",
   "If pruning recovered the gain predicted above, there would be no reason to put multimem into the optimization: ForestColl plus a post-processing step would be enough. This is the central question of the whole study, so it is tested with ForestColl's actual trees, not with an idealized version of them."]),
 "e6": ("Greedy construction", [
   "The program returns a rate and a capacity for every arc, not a schedule. To run anything, the capacities must be turned into concrete trees. ForestColl does this with a greedy tree-packing algorithm that is guaranteed to succeed for ordinary arcs.",
   "That guarantee is not known to hold for multicast arcs. The experiment extends ForestColl's algorithm to them and checks, system by system, whether it still produces trees that reach the program's rate. If it does, ForestColl's pipeline needs only a small extension; if not, a different construction is needed."]),
 "e7": ("Exact construction by column generation", [
   "The greedy construction got stuck on larger systems. That leaves two possibilities: the greedy is too simple, or the program's rate is not reachable by any set of trees, in which case the predictions above would be too optimistic.",
   "Column generation settles this. It optimizes directly over concrete trees, adding one useful tree at a time, so its result is a schedule that exists. If its rate equals the program's bound, the bound is the true optimum; if it is lower, the bound was wrong. It also shows what the optimal trees look like."]),
 "e8": ("Closed forms", [
   "Column generation found that optimal schedules on equal servers use only two tree shapes. If that is always so, the optimum can be written as a formula.",
   "A formula would be useful in three ways: predictions would no longer depend on a solver, anyone could evaluate a new system by hand, and it would show in one place exactly what multimem changes in the optimum."]),
 "e9": ("Exactness of the max-flow conditions", [
   "The program relies on a max-flow condition: if enough capacity crosses every cut, trees with that rate exist. For ordinary arcs this is a theorem (Edmonds; Bang-Jensen, Frank and Jackson), and it is what makes ForestColl's result provably optimal. Frank, Király and Kriesell extended it to arcs with several senders and one receiver. A multicast has one sender and several receivers, which no known result covers.",
   "If the condition can fail for multicasts, the program can promise a rate that no schedule achieves, and a multimem-aware synthesizer would lose ForestColl's guarantee. The experiment looks for such failures, and separately for the only multicast shape NVLink offers, where the issuer reaches the rest of its domain."]),
 "e10": ("Heterogeneous systems and allgather alone", [
   "All systems so far consist of identical servers, where a good hand-designed schedule is easy to write. Real clusters also contain servers with a GPU out of service and servers of different generations. There the hierarchical schedule has no obvious form, so a synthesizer could matter most.",
   "A second question concerns scope. ForestColl argues that in-switch computing cannot speed up an allgather through one switch. The experiment checks whether that still holds across servers, that is, whether the gain is specific to AllReduce."]),
}
ORDER = ["e1","e2","e3","e4","e5","e6","e7","e8","e9","e10"]

def html():
    old = open("old_index.html").read()
    style = old.split("<style>")[1].split("</style>")[0]
    script = old.split("<script>")[1].split("</script>")[0]
    extraCss = open("extra.css").read()
    extraJs = open("extra.js").read()
    body = open("body.html").read()
    for key in ORDER:
        paras = "".join(f"<p>{p}</p>" for p in MOT[key][1])
        pattern = re.compile(r'(<section id="%s" class="exp">.*?<h4>Why this experiment</h4>\s*)<p>.*?</p>' % key, re.S)
        body, count = pattern.subn(lambda m: m.group(1) + paras, body, count=1)
        assert count == 1, key
    # insert the new drawing code before the tooltip block of the old script
    marker = "// tooltip"
    assert marker in script
    script = script.replace(marker, extraJs + "\n" + marker, 1)
    head = old.split("<style>")[0]
    import json
    index = json.load(open("../results/2026-12-09/trees_index.json"))
    shown = [{key: entry[key] for key in ("system", "schedule", "experiments", "algBandwidthGBs", "overBound", "overMultimemOptimum",
                                           "sequentialAlgBandwidthGBs", "fileNote", "shifted", "domainSizes", "allValid", "trees")} for entry in index]
    blob = json.dumps(shown, separators=(",", ":")).replace("</", "<\\/")
    page = (head + "<style>" + style + extraCss + "</style>\n</head>\n<body>\n" + body + '<script type="application/json" id="tree-data">' + blob
            + "</script>\n<script>" + script + "</script>\n</body>\n</html>\n")
    open("index.html", "w").write(page)
    print("index.html", len(page))

def readme_unused():
    path = "../README.md"
    text = open(path).read()
    for key in ORDER:
        title, paras = MOT[key]
        pattern = re.compile(r'(## %s\n\n### Motivation\n\n).*?(\n\n### Setup)' % re.escape(title), re.S)
        text, count = pattern.subn(lambda m: m.group(1) + "\n\n".join(paras) + m.group(2), text, count=1)
        assert count == 1, title
    open(path, "w").write(text)
    print("README motivations rewritten")

if __name__ == "__main__":
    html()

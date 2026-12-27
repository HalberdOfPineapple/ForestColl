"""Render the experiment 01 report as a standalone, printable HTML document."""
import ast
import base64
import json
from fractions import Fraction
from math import gcd
import re
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / 'results'
README = (ROOT / 'README.md').read_text()
# Define the names once. The same labels appear in prose, legends and tables.
ARMS = {
    'A': ('ForestColl', 'Design one broadcast tree per piece. Run it backward to collect contributions and forward to distribute the sum.'),
    'B': ('ForestColl + Joint Planning', 'Let reduction and broadcast take different routes. Plan both together using point-to-point sends.'),
    'C': ('ForestColl + Pruning (select before)', 'Pick the fastest tree count using only point-to-point transfers. Prune the winner.'),
    'D': ('ForestColl + Pruning (select after)', 'Prune every candidate. Pick the tree count that wins with switch operations.'),
    'E': ('Joint Planning + Pruning (fixed shares)', 'Prune a plan that matches B’s rate. Keep the same amount of data on each tree.'),
    'F': ('Joint Planning + Pruning (refit shares)', 'Start with E. Move data among the trees already used in each phase.'),
    'G': ('Joint Planning + Pruning (symmetric refit)', 'Let each phase also use the other phase’s routes in reverse. Prune and redistribute the data.'),
    'H': ('Hierarchical AllReduce', 'Fix three stages in advance. Reduce locally, exchange sums across servers, then multicast locally.'),
    'I': ('Multimem-integrated optimizer', 'Build new trees and choose data shares with point-to-point sends, multicast and load-reduce available from the start.'),
    'J': ('Joint refit with both tree versions', 'Keep both point-to-point and pruned trees in both directions. Choose all shares together.'),
}


def arm(key):
    name = ARMS[key][0]
    return f'<a class="arm" href="#arm-{key}"><b>{key}</b> {name}</a>'


def table(head, rows, cls=''):
    def cell(value):
        if value is None:
            return '—'
        if isinstance(value, float):
            return f'{value:,.1f}'
        return str(value)
    headers = ''.join(f'<th scope="col">{v}</th>' for v in head)
    body = []
    for row in rows:
        assert len(row) == len(head)
        cells = ''.join(f'<td>{cell(v)}</td>' for v in row[1:])
        body.append(f'<tr><th scope="row">{row[0]}</th>{cells}</tr>')
    return f'<div class="wrap"><table class="{cls}"><thead><tr>{headers}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def records(day, name):
    return [json.loads(line) for line in (RESULTS / f'2026-12-{day}' / (name+'.jsonl')).read_text().splitlines()]


def original_table(prefix):
    block = README[README.index('| '+prefix):].split('\n\n')[0]
    return [[escape(v.strip().replace('`','')) for v in line.strip('|').split('|')]
            for line in block.splitlines()[2:]]


def image(day, filename, alt):
    path = RESULTS / f'2026-12-{day}/figures' / filename
    mime = 'svg+xml' if filename.endswith('svg') else 'png'
    src = base64.b64encode(path.read_bytes()).decode()
    return f'<img alt="{escape(alt)}" src="data:image/{mime};base64,{src}">'


def bar(value, maximum, color='green', unit=''):
    return (f'<div class="measure"><span><i class="{color}" style="width:{100*value/maximum:.5f}%"></i></span>'
            f'<strong>{value:.1f}{unit}</strong></div>')


comparison = sorted(records('27', 'comparison/comparison'), key=lambda r: (r['nicGbps'], r['servers']))
cases = {(r['servers'], r['nicGbps']): r['ratesGBps'] for r in comparison}
assert len(comparison) == len(cases) == 6 and all(set(c) == set(ARMS) for c in cases.values())


def matrix(speed, keys):
    group = [r for r in comparison if r['nicGbps'] == speed]
    body = [[arm(k)] + [f"{r['ratesGBps'][k]:.3f}" for r in group] for k in keys]
    body.append(['<a href="#comparison"><strong>Exact optimizer · schedule replay</strong></a>'] +
                [f"<strong>{r['exactGBps']:.3f}</strong>" for r in group])
    return table(['Method · GB/s','2 servers','4 servers','8 servers'],body)


def comparison_tables():
    replay = {r['file']:r for r in records('27','comparison/replay')}
    limits, searches, choices = [], [], []
    for row in comparison:
        m, line = row['servers'], row['nicGbps']
        label = '400' if line == 400 else '800 *'
        saved = replay[row['exactSchedule']]
        test = saved['replay']
        assert test['GBps'] == row['exactGBps'] and test['rate'] == saved['refit']['rate']
        assert abs(row['boundGBps'] - test['GBps']) < 1e-6
        tight = 'NIC and NVLink' if 'nvl_out' in test['limitingPorts'] else 'NIC'
        limits.append([m, label, test['trees'], f"{test['steps']:,}", tight, f"{test['GBps']:.3f}",
                       f"{row['boundGBps']:.3f}"])
        search = row['search']
        gap = 1 - Fraction(search['replayRate'])/Fraction(test['rate'])
        searches.append([m, label, search['seconds'], 'Yes' if search['pricingAllOptimal'] else 'Time limit',
                         f"{row['ratesGBps']['I']:.3f}", f"{float(gap):.2e}" if gap else '0',
                         'Yes' if search['originalTreesSuffice'] else 'No'])
        choices.append([m, label] + [f"{row['ratesGBps'][k]:.3f} ({row['selected'][k]})" for k in 'CD'])
    return dict(selection=table(['Servers','Gb/s per GPU',arm('C'),arm('D')], choices),
                expanded=table(['Servers','Gb/s per GPU','Trees','Steps','Full ports','Replay · GB/s','Flow bound · GB/s'], limits),
                searchRuns=table(['Servers','Gb/s per GPU','CPU run (s)','Pricing solved','I · GB/s','Relative gap','Routes suffice'], searches),
                gains=image('27','comparison.png','Gain of the exact AllReduce schedule over each of the ten references'))


# Paths are relative to the experiment root. Named functions are resolved at
# build time so that readers see matching source and line numbers offline.
IMPLEMENTATION = {
    'Compare': [('run_comparison.py', 'generate_candidates', 'integer_flow', 'baseline_rates', 'replay_piece',
                  'replay_all_roots', 'run_exact', 'compare_search')],
    'Verify': [('multimem_optimal.py', 'optimize', 'templates', 'replay', 'phase_bound', 'fit', 'verify', 'audit')],
    'Single': [('multimem_optimal.py', 'source_bound', 'broadcast')],
    'Graph': [('exact_packing.py', 'solve_graph', 'cheapest_delivery', 'verify_graph')],
    'P1': [('../../pipeline_allgather.py','optimal_pipeline_spanning_trees','scale_to_integer_capacities'),
           ('presentation/code_walkthrough/trace_walkthrough.py','buildGraph','traceOriginal')],
    'P2': [('../../pipeline_allgather.py','OptimalBranchingsAlgo.test','OptimalBranchingsAlgo.binary_search',
            'OptimalBranchingsAlgo.binary_search_fixed_k','OptimalBranchingsAlgo.convertToRuntime')],
    'P3': [('../../pipeline_allgather.py','OptimalBranchingsAlgo.removeSwitchNodes')],
    'P4': [('../../pipeline_allgather.py','BranchingGenerator.test_edge','BranchingGenerator.generate')],
    'P5': [('../../pipeline_allgather.py','flat_edge_map','mapBackSwitchNodes','optimal_pipeline_spanning_trees')],
    'P6': [('../../to_xml.py','construct_algo_allreduce'),('run_unequal.py','overlappedTreesSpeed')],
    'A': [('../../pipeline_allgather.py', 'optimal_pipeline_spanning_trees'),
          ('../../pipeline_allgather.py', 'OptimalBranchingsAlgo.binary_search'),
          ('../../to_xml.py', 'construct_algo_allreduce'),
          ('run_unequal.py', 'forestCollAllGatherSpeed', 'overlappedTreesSpeed')],
    'B': [('run_unequal.py', 'main'), ('general_lp.py', 'solve'),
          ('hyperarc_lp.py', 'solveCollective'), ('run_joint_pruning.py', 'edges', 'fit')],
    'C': [('run_pruning.py', 'forestCollTrees', 'treeOperations', 'addLoads', 'evaluate'),
          ('summarize_pruning.py', 'fastest', 'main')],
    'D': [('summarize_pruning.py', 'fastest', 'main'), ('run_pruning.py', 'evaluate')],
    'E': [('run_joint_pruning.py', 'edges', 'replay', 'score', 'evaluate'),
          ('run_pruning.py', 'treeOperations', 'addLoads')],
    'F': [('run_joint_pruning.py', 'fit', 'evaluate'), ('colgen.py', 'solveMaster')],
    'G': [('run_joint_pruning.py', 'evaluate', 'fit')],
    'J': [('certify_refit.py', 'tree_costs', 'certify', 'main'), ('run_joint_pruning.py', 'edges', 'replay')],
    'H': [('export_schedules.py', 'hierarchical'), ('run_measured.py', 'module')],
    'I': [('hyperarc_lp.py', 'hyperarcTeams', 'portUsage', 'addFlowNetwork', 'solveCollective'),
          ('colgen.py', 'buildArcs', 'reductionArcs', 'solveMaster', 'cheapestTree', 'columnGeneration'),
          ('general_colgen.py', 'module')],
}


def source_guide(key):
    links = []
    for name, *names in IMPLEMENTATION[key]:
        path = (ROOT / name).resolve()
        repo_name = path.relative_to(ROOT.parents[1])
        source = path.read_text()
        lines = source.splitlines()
        tree = ast.parse(source)
        for symbol in names:
            node = tree
            if symbol != 'module':
                for part in symbol.split('.'):
                    node = next(n for n in node.body if getattr(n, 'name', '') == part)
            start = getattr(node, 'lineno', 1)
            end = getattr(node, 'end_lineno', len(lines))
            target = f'{key}-{path.stem}-{symbol}'
            title = 'Full script' if symbol == 'module' else symbol + '()'
            links.append(f'<button type="button" data-code="{target}" data-file="{path.name}" '
                         f'data-start="{start}" data-end="{end}" data-path="{repo_name}">'
                         f'{path.name} · {title} · L{start}–{end}</button>')
    return '<div class="source-links">' + ''.join(links) + '</div>'


def broadcast_pair():
    """Show each GPU once per route. One orange arrow means one NIC send."""
    def diagram(local):
        name = 'one' if local else 'many'
        title = 'One crossing + local delivery' if local else 'NIC only'
        green, orange = '#006c5e', '#ba4e1a'
        svg = [f'<div><strong>{title}</strong><svg role="img" aria-label="{title}, with {1 if local else 15} network sends" viewBox="0 0 400 315">']
        for color in (green, orange):
            svg.append(f'<defs><marker id="{name}{color[1:]}" orient="auto" markerWidth="6" markerHeight="6" refX="5" refY="3"><path d="M0 0L6 3L0 6Z" fill="{color}"/></marker></defs>')
        def arrow(x,y,u,v,color=orange):
            svg.append(f'<path d="M{x} {y}L{u} {v}" stroke="{color}" stroke-width="1.9" marker-end="url(#{name}{color[1:]})"/>')
        def label(x,y,words,color='#182e38',size=14):
            svg.append(f'<text x="{x}" y="{y}" text-anchor="middle" style="fill:{color};font-size:{size}px;font-weight:600">{words}</text>')
        def gpu(x,y,id):
            svg.append(f'<circle cx="{x}" cy="{y}" r="18" fill="{"#254653" if id[0]=="A" else "#4166af"}"/>')
            label(x,y+5,id,'white')
        if local:
            arrow(116,36,284,36)
            label(200,24,'1 NIC send',orange)
            for x,server in [(96,'A'),(304,'B')]:
                gpu(x,36,server+'0')
                arrow(x,56,x,105,green)
                label(x+50 if x==96 else x-50,85,'1 write',green)
                svg.append(f'<rect x="{x-83}" y="108" width="166" height="35" rx="6" fill="#d7eee8"/>')
                label(x,131,'NVSwitch '+server,green)
                for i in range(7):
                    u=x-72+24*i
                    arrow(x-54+18*i,144,u,187,green)
                for i in range(4):
                    u=x-66+44*i
                    gpu(u,215,server+str(i+1))
                for i in range(3):
                    gpu(x-44+44*i,260,server+str(i+5))
                label(x,305,'7 local peers',green)
        else:
            gpu(200,28,'A0')
            for i in range(8):
                x=25+50*i
                arrow(179+6*i,49,x,127)
                gpu(x,148,'B'+str(i))
            label(316,33,'8 sends from A0',orange)
            for i in range(1,8):
                x=50*i
                arrow(7+i*5,168,x,251)
                gpu(x,272,'A'+str(i))
            label(263,188,'7 sends from B0',orange)
        return ''.join(svg)+'</svg></div>'
    return '<div class="pathPair">'+diagram(True)+diagram(False)+'</div>'


def allocation_table(records):
    rows = []
    for speed in (400, 800):
        case = next(r for r in records if r['servers'] == 2 and r['nicGbps'] == speed)
        for variant, phase, label in [('solver','fixed','E'), ('solver','refit','F'),
                                      ('symmetric','before','G before refit'), ('symmetric','refit','G')]:
            item = case['variants'][variant][phase]
            _, broadcast, _, reduction = item['shares']
            rows.append([label, str(speed) + (' *' if speed == 800 else ''),
                         f'{100*broadcast:.2f}', f'{100*reduction:.2f}'])
    return table(['Method or step', 'NIC (Gb/s)', 'Broadcast via NICs only (MB)',
                  'Reduction via NICs only (MB)'], rows)


def phase_trace():
    """Derive the running example from the recorded, unscaled topology."""
    trace = json.loads((RESULTS / '2026-12-17/walkthrough_trace.json').read_text())['original']['2']
    roots = {r for r, _, _ in trace['paths']}
    count = len(roots)
    k, scale = trace['k'], trace['U']
    assert (count, k, scale) == (8, 6, 3.5)
    assert abs(count*k/scale - trace['allGather']) < 1e-8
    reciprocal = Fraction(scale) / k
    p, q = reciprocal.numerator, reciprocal.denominator
    tree_rate = Fraction(gcd(q, 10, 2), p)
    assert tree_rate * k == 1 / reciprocal
    assert (10 / tree_rate, 2 / tree_rate) == (35, 7)
    loads = {}
    mapped = []
    for root, copies, paths in trace['paths']:
        assert len(paths) == count-1
        for path in paths:
            for edge in zip(path, path[1:]):
                loads[edge] = loads.get(edge, 0) + copies
        if root == 'A0':
            hop = next(path[1] for path in paths if path[0]=='A0' and path[-1]=='A1')
            cross = next(path for path in paths if path[0][0]!=path[-1][0])
            mapped.append([len(mapped)+1, copies, f'{100*copies/k:.2f}%', f'{48*copies/(count*k):g} MB',
                           'Network switch' if hop=='IB' else hop, cross[0]+' → '+cross[-1]])
    assert len(loads) == 32 and [r[1] for r in mapped] == [3,2,1]
    for edge, load in loads.items():
        assert load == loads[edge[::-1]] == scale*(2 if 'IB' in edge else 10)
    outgoing = {v:via for u,v,via in trace['edgeMap'] if u=='A0'}
    local, nic = outgoing['A1']['NVSwitch A'], outgoing['A1']['IB']
    remote = outgoing['B0']['IB']
    assert (local, nic, remote) == (35,4,3)
    svg = f"""<div class="drawing"><svg viewBox="0 0 780 224" role="img" aria-label="A0 sends 35 copies by NVSwitch and 7 by the network. Logical budgets are 39 to A1 and 3 to B0.">
    <defs><marker id="capend" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#496671"/></marker></defs>
    <g text-anchor="middle" font-size="15" font-weight="600"><text x="201" y="22">Copies assigned to physical paths</text><text x="595" y="22">Logical edges after splitting</text></g>
    <path d="M398 14V212" stroke="#cadbd9"/>
    <g fill="none" stroke="#496671" stroke-width="2" marker-end="url(#capend)">
    <path d="M62 110L130 71"/><path d="M62 132L130 172"/><path d="M275 71H335"/><path d="M275 161L343 90"/><path d="M275 172H335"/>
    <path d="M471 110L699 72"/><path d="M471 132L699 171"/></g>
    <rect x="132" y="49" width="142" height="44" fill="#dff0ea" rx="7"/><rect x="132" y="149" width="142" height="44" fill="#faeadd" rx="7"/>
    <g text-anchor="middle" font-size="15"><text x="203" y="77">NVSwitch A</text><text x="203" y="177">Network switch</text>
    <text x="89" y="76">{local}</text><text x="88" y="171">{nic+remote}</text><text x="304" y="60">{local}</text><text x="295" y="125">{nic}</text>
    <text x="305" y="163">{remote}</text><text x="580" y="76">{local} + {nic} = {local+nic} copies</text><text x="580" y="176">{remote} copies</text></g>"""
    for x,y,gpu in [(42,121,'A0'),(360,71,'A1'),(360,172,'B0'),(451,121,'A0'),(724,71,'A1'),(724,172,'B0')]:
        svg += f'<circle cx="{x}" cy="{y}" r="22" fill="#204751"/><text text-anchor="middle" x="{x}" y="{y+5}" style="fill:white">{gpu}</text>'
    return {
        'budget': table(['Quantity','Calculation','Value'],[
            ['Reciprocal of optimal rate','1/x<sup>∗</sup> = p/q',str(reciprocal)],
            ['Rate per root','x<sup>∗</sup> = q/p',f'{1 / reciprocal} ≈ {k/scale:.3f}'],
            ['Rate per tree','y = gcd(q, 10, 2) / p',str(tree_rate)],
            ['Copies per root','k = x<sup>∗</sup> / y',k],
            ['Each NVLink direction','10 / y',f'{local} copies'],
            ['Each NIC direction','2 / y',f'{nic+remote} copies'],
            ['Flow required to each GPU','N × k',f'{count*k} copies']]),
        'splitDiagram':svg+'</svg></div>',
        'packing': table(['Tree root','Proposed edge','Accepted copies','Decision'],
            [[r, u+' → '+v, w, action] for (r,_,u,v,w),action in zip(trace['edgeTests'][:4],
                ['Extend all six','Split into 3 + 3','Extend this group','Skip this edge'],strict=True)]),
        'mapped':table(['Tree','Copies','Root share','Data','A0 → A1 via','Cross-server hop'],mapped),
    }


def build():
    content = {'registry':table(['Method','What changes for the same AllReduce?'],[
        [arm(k),desc] for k,(name,desc) in ARMS.items()], 'text'),
        'main':matrix(400,ARMS),'fast':matrix(800,ARMS)}
    certs = sorted(records('27','refit_certificates'),key=lambda r:(r['nicGbps'],r['servers']))
    rate_rows, mix_rows = [], []
    for row in certs:
        m, speed = row['servers'], row['nicGbps']
        unit = str(speed) + (' *' if speed==800 else '')
        data = cases[m,speed]
        proof = row['full']
        bound = sum(Fraction(c)*Fraction(p) for c,p in zip(row['capacities'],proof['prices'],strict=True))
        assert bound == Fraction(proof['rate'])
        rate_rows.append([m,unit]+[f'{data[key]:.3f}' for key in 'FGJI']+[f'{float(bound):.3f}'])
        for phase in ('B','R'):
            shares = [Fraction(proof['shares'][phase+'_'+k]) for k in ('switch','plain','nic')]
            assert sum(shares)==1
            bars = ''.join(f'<i class="{color}" style="width:{100*float(v)}%"></i>'
                          for v,color in zip(shares,('green','blue','orange')))
            mix_rows.append([m, unit, 'Broadcast' if phase=='B' else 'Reduction',
                             '<div class="stack">'+bars+'</div>']+[f'{100*float(v):.2f}%' for v in shares])
    content['certTable'] = table(['Servers','Gb/s per GPU','F','G','J','I','Upper bound'],rate_rows)
    content['certMix'] = table(['Servers','Gb/s per GPU','Phase','Shares','Switch · green','Local sends · blue','NIC only · orange'],mix_rows)
    checks = records('04','checks')
    single = [r for r in checks if r['part']=='closed_form' and r['collective']=='allreduce']
    content['single'] = table(['GPUs',arm('A'),arm('I'),'Hypothetical switch excluding issuer'],
        [[n]+[478/next(r['timePerByte'] for r in single if r['n']==n and r['semantics']==s)
               for s in ('none','h100','self_excluding')] for n in [2,3,4,8]])
    content['teams'] = table(['GPUs','Two-shot · GB/s',arm('I')+' · GB/s'],
        [[r['n'],478/r['twoShot'],478/r['timePerByte']] for r in checks if r['part']=='all_team_sizes'])
    content['ideal']=table(['GPUs per domain','Domains','NIC per GPU',arm('A'),arm('H'),arm('I')],
        [[8 if 'H100' in a else 72,m,str(int(b)*8)+' Gb/s'+(' *' if 'H100' in a and b=='100' else ''),fc,h,i]
         for a,m,b,ratio,fc,h,i,_,_ in original_table('Domains | m | b')])
    raw = [r for r in records('27','comparison/candidates') if r['servers']==[8,8] and r['cost']=='measured'
           and r['nic']==46 and r['seed']==0]
    raw.sort(key=lambda r:r['treesPerRoot'])
    content['sweep']=table(['Trees per root','Before pruning · GB/s','After pruning · GB/s'],[
        [str(r['treesPerRoot'])+(' (auto)' if r['fixedTreeCount'] is None else ''),
         bar(r['algBandwidth']['unpruned'],300,'blue'),bar(r['algBandwidth']['pruned'],300)] for r in raw])
    content.update(comparison_tables())
    joint = records('24','joint_pruning')
    content.update(phase_trace())
    content.update({'src'+key:source_guide(key) for key in IMPLEMENTATION})
    content['broadcastPair'] = broadcast_pair()
    fast_pair = next(r['variants'] for r in joint if r['servers']==2 and r['nicGbps']==800)
    content['gBenefit'] = table(['Method', 'NIC-only broadcast', 'NIC-only reduction', 'NVLink out', 'NVLink in', 'AllReduce'], [
        [name, f"{100*row['shares'][1]:.2f} MB", f"{100*row['shares'][3]:.2f} MB",
         f"{100*row['utilization']['nvl_out']:.1f}%", f"{100*row['utilization']['nvl_in']:.1f}%",
         f"{row['algBW']:.1f} GB/s"]
        for name, row in [('F', fast_pair['solver']['refit']), ('G', fast_pair['symmetric']['refit'])]])
    content['allocations']=allocation_table(joint)
    plan=next(r for r in joint if r['servers']==2 and r['nicGbps']==400)['variants']['solver']
    # Two servers, 16 rotated roots. Packet costs from hyperarc_lp.COSTS["measured"].
    content['eShare'] = str(plan['fixed']['shares'][1])
    content['fShare'] = str(plan['refit']['shares'][1])
    splits = []
    for label, key, limit in [('E', 'fixed', 'NIC'), ('F', 'refit', 'NIC and NVLink in'),
                              ('All local delivery via multicast (calculated)', None, 'NVLink in')]:
        z = plan[key]['shares'][1] if key else 0.0
        nvl_in = 2 * (1.125 + 8 * (0.231 + 0.021)) + (1-z) * 16 * (1.125 + 0.009)
        nvl_out = 2 * (0.25 + 8 * 1.125) + (1-z) * 2 * (1.125 + 8 * 0.125)
        nic = 2 + 14*z
        rate = 16 * min(46/nic, 420/nvl_in, 420/nvl_out)
        if key:
            for port, value in [('nvl_in', nvl_in), ('nvl_out', nvl_out), ('nic_in', nic), ('nic_out', nic)]:
                assert abs(plan[key]['bytes'][port] - value) < 1e-8
            assert abs(plan[key]['algBW'] - rate) < 1e-8
        splits.append([label, f'{100*(1-z):.2f} MB', f'{100*z:.2f} MB',
                       limit, f'{rate:.1f} GB/s'])
    content['splitLimits'] = table(['Broadcast split', 'One crossing', 'NIC only', 'Limiting ports', 'AllReduce rate'], splits)
    content['ports']=table(['GPU port']+[arm(k) for k in 'BEF'],[[label]+[
        bar(100*plan[key]['utilization'][p],100,'green' if p.startswith('nvl') else 'blue','%')
        for key in ('before','fixed','refit')] for label,p in zip(
        ['NVLink in','NVLink out','NIC in','NIC out'],['nvl_in','nvl_out','nic_in','nic_out'])])
    routes=json.loads((RESULTS/'2026-12-09/trees_index.json').read_text())
    shares=[]
    for rate in (46,92):
        trees=next(r['trees'] for r in routes if r['name']==f'optimum_measured_k2_n8_b{rate}')
        for phase in ('b','r'):
            parts=[0.,0.,0.]
            for t in trees:
                if t['k']==phase:
                    parts[0 if t['m'] else 2 if all(u[2] for u in t['u']) else 1]+=100*t['s']
            assert abs(sum(parts)-100)<.02
            stack=''.join(f'<i class="{c}" style="width:{v}%"></i>' for v,c in zip(parts,['green','blue','orange']))
            shares.append(['400 Gb/s' if rate==46 else '800 Gb/s *','Broadcast' if phase=='b' else 'Reduction',
                           '<div class="stack">'+stack+'</div>',*[f'{v:.1f}%' for v in parts]])
    content['shares']=table(['NIC per GPU','Phase','Payload split','Local multicast or load-reduce','Local point-to-point','NIC only'],shares)
    for key,phase,j in [('local','broadcast',1),('plain','broadcast',2),('relay','broadcast',3),('reduce','reduction',1)]:
        content[key]=image('09',f'trees/optimum_measured_k2_n8_b46__root0_0__{phase}_{j}.svg',f'Multimem-integrated optimizer, {phase} tree {j}')
    content['greedy']=table(['System','Copies per root','Slack','Trees per direction','Time ratio','Failed attempts'],
        [[r[0].replace('b = 100','800 Gb/s *').replace('b = 50','400 Gb/s'),*r[1:3],r[3] or '—',*r[4:]]
         for r in original_table('System | K |')])
    content['construct']=table(['Servers','NIC per GPU','Time ratio','Iterations','Pricing solved','CPU run (s)'],
        [[r['k'],'400 Gb/s' if r['b']==46 else '800 Gb/s *',f"{r['colgenOverBound']:.6f}",r['iterations'],
        'Yes' if r['pricingAllOptimal'] else 'Time limit',r['seconds']] for r in records('09','colgen_measured') if r['n']==8])
    content['formula']=image('04','closed_form.png','Predicted speed divided by NVLink speed, formula versus linear program')
    content['cuts']=table(['Random networks','Cases with gap','Largest ratio'],original_table('Instances | With a gap'))
    content['unequal']=table(['Topology',arm('A'),arm('B'),arm('I')],
        [[r['system'].replace('b = 100','800 Gb/s *').replace('b = 50','400 Gb/s').replace('b = 25','200 Gb/s'),
          r['forestColl'],r['forestCollJointPlanning'],r['multimem']] for r in records('16','unequal')])
    content['nic']=table(['Servers and NIC','60%','70%','80%','92%','100%'],
        [r for r in original_table('System, NIC | NIC efficiency') if '400' in r[0]])
    content['penalty']=table(['Servers and NIC','1.00','1.05','1.10','1.15','1.20','1.30','1.40'],
        [r for r in original_table('System, NIC | Multimem penalty') if '400' in r[0]])
    content['time']=table(['Payload per GPU',arm('G'),arm('I'),'Difference (µs)'],[
        [f'{size} MiB',f'{a:.2f}',f'{b:.2f}',f'{a-b:.2f}'] for size in (1,16,256,1024)
        for a,b in [[size*1048576/1000/cases[2,400][k] for k in 'GI']]])
    folder = RESULTS/'2026-12-27/optimal'
    index = json.loads((folder/'index.json').read_text())
    rates = {r['file']:Fraction(r['exact']) for r in index['records']}
    content['sourceRates'] = image('27', 'broadcast_streams.png', 'Distinct streams in two broadcast schedules')
    content['rateChecks'] = table(['Servers', 'Gb/s per GPU', 'Broadcast', 'AllGather', 'ReduceScatter', 'AllReduce'],
        [[m, '400' if b==46 else '800 *'] + [f"{float(rates[f'{kind}_m{m}_b{b}.json']):.3f}"
         for kind in ('broadcast','allgather','reducescatter','allreduce')] for b in (46,92) for m in (2,4,8)])
    audits = []
    for b in (46,92):
        record = json.loads((folder/f'audit_b{b}.json').read_text())
        exact = Fraction(record['rate'])
        info = record['audit']
        assert info['originalTreesSuffice'] and Fraction(info['bestRateOnOriginalTrees']) == exact
        audits.append(['400' if b == 46 else '800 *', f"{float(1-Fraction(info['normalizedRate'])/exact):.2e}",
                       f"{float(exact):.3f} GB/s", "Yes"])
    content['legacyChecks'] = table(['Gb/s per GPU','Relative gap at saved proportions','Exact refit rate','Same routes suffice'],audits)
    files = ['results/2026-12-27/refit_certificates.jsonl','results/2026-12-17/walkthrough_trace.json','README.md','01_multimem_optimum.md','hyperarc_lp.py','run_pruning.py','summarize_pruning.py',
             'run_joint_pruning.py','colgen.py','run_measured.py','results/2026-12-09/measured_cost.jsonl',
             'results/2026-12-16/pruning_summary.json','results/2026-12-24/joint_pruning.jsonl',
             'results/2026-12-09/trees_index.json']
    files.extend(['OPTIMIZER.md','run_optimal.py','five_node_broadcast.json','test_multimem_optimal.py',
                  '../../notes/optimality_proof.md','results/2026-12-27/optimal/index.json'])
    files.extend(['test_comparison.py', 'results/2026-12-16/pruning.jsonl'])
    files.extend(str(p.relative_to(ROOT)) for p in sorted((RESULTS/'2026-12-27/comparison').glob('*.json*')))
    for record in index['records']:
        files.append('results/2026-12-27/optimal/' + record['file'])
        if record['source'] and record['source'] not in files:
            files.append(record['source'])
    files.extend(sorted({entry[0] for group in IMPLEMENTATION.values()
                         for entry in group if entry[0] not in files}))
    downloads = []
    for name in files:
        path = ROOT / name
        data = base64.b64encode(path.read_bytes()).decode()
        downloads.append(f'<a href="data:application/octet-stream;base64,{data}" download="{path.name}">{path.resolve().relative_to(ROOT.parents[1])}</a>')
    content['files']='<div class="files">'+' '.join(downloads)+'</div>'
    template=(HERE/'findings.template.html').read_text()
    ids=re.findall(r'<section id="([^"]+)" data-title="([^"]+)">',template)
    content['nav']=''.join(f'<a href="#{k}">{title}</a>' for k,title in ids)
    def sub(match):
        key=match[1]
        return arm(key) if key in ARMS else content[key]
    page=re.sub(r'\{\{(\w+)\}\}',sub,template)
    assert '{{' not in page
    (ROOT / 'ForestColl-01-Phase-Walkthrough.html').write_text(page)


if __name__=='__main__':
    build()

// Headless post-script for the S8 atoms (study, src/full/study/ghidra_run.py). Static analysis only.
// args: <out.json> <topN> <decompile_timeout_s>
// Writes one JSON object: meta (version, language, memory blocks), S8a raw decompiled C of the ELF entry
// function + the topN largest functions, S8b P-code op histogram (all instructions), S8c call graph stats,
// S8d string references per function, SB4 P-code op 3-grams per function body. Name and address normalization is done in Python.
import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.*;
import ghidra.framework.Application;
import ghidra.program.model.listing.*;
import ghidra.program.model.address.*;
import ghidra.program.model.mem.*;
import ghidra.program.model.pcode.PcodeOp;
import ghidra.program.model.symbol.*;
import java.io.*;
import java.util.*;

public class GhidraAtoms extends GhidraScript {
    static final int MAX_NGRAMS = 300, MAX_STR_FN = 512, MAX_STR_PER_FN = 32, MAX_STR_LEN = 120;

    static String q(String s) {
        if (s == null) return "null";
        StringBuilder b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') b.append('\\').append(c);
            else if (c == '\n') b.append("\\n");
            else if (c == '\t') b.append("\\t");
            else if (c < 0x20 || c > 0x7e) b.append(String.format("\\u%04x", (int) c));
            else b.append(c);
        }
        return b.append('"').toString();
    }

    static String counter(Map<String, Integer> m) {
        StringBuilder b = new StringBuilder("{");
        boolean first = true;
        for (Map.Entry<String, Integer> e : m.entrySet()) {
            if (!first) b.append(',');
            first = false;
            b.append(q(e.getKey())).append(':').append(e.getValue());
        }
        return b.append('}').toString();
    }

    static Function resolve(Function f) {
        if (f != null && f.isThunk()) {
            Function t = f.getThunkedFunction(true);
            if (t != null) return t;
        }
        return f;
    }

    @Override
    public void run() throws Exception {
        long t0 = System.currentTimeMillis();
        String[] a = getScriptArgs();
        int topn = Integer.parseInt(a[1]);
        int dto = Integer.parseInt(a[2]);
        Program p = currentProgram;
        FunctionManager fm = p.getFunctionManager();
        Listing listing = p.getListing();
        StringBuilder o = new StringBuilder("{");
        o.append("\"ghidra_version\":").append(q(Application.getApplicationVersion()));
        o.append(",\"language\":").append(q(p.getLanguageID().getIdAsString()));
        o.append(",\"compiler\":").append(q(p.getCompilerSpec().getCompilerSpecID().getIdAsString()));
        o.append(",\"blocks\":[");
        boolean fb = true;
        for (MemoryBlock mb : p.getMemory().getBlocks()) {
            if (!mb.isLoaded()) continue;
            if (!fb) o.append(',');
            fb = false;
            o.append('[').append(mb.getStart().getOffset()).append(',').append(mb.getEnd().getOffset()).append(']');
        }
        o.append(']');

        // ---- functions, call graph (S8c)
        List<Function> fs = new ArrayList<>();
        int nThunk = 0, nExt = 0;
        for (Function f : fm.getFunctions(true)) {
            if (f.isThunk()) nThunk++;
            else fs.add(f);
        }
        for (Function f : fm.getExternalFunctions()) nExt++;
        Map<Function, Integer> idx = new HashMap<>();
        for (int i = 0; i < fs.size(); i++) idx.put(fs.get(i), i);
        List<List<Integer>> adj = new ArrayList<>();
        Map<String, Integer> ext = new TreeMap<>(), named = new TreeMap<>();
        int nEdges = 0, maxOut = 0, nNamed = 0;
        for (Function f : fs) {
            if (!f.getName().startsWith("FUN_")) nNamed++;
            Set<Integer> outs = new TreeSet<>();
            for (Function c0 : f.getCalledFunctions(monitor)) {
                Function c = resolve(c0);
                if (c == null) continue;
                if (c.isExternal()) {
                    ext.merge(c.getName(), 1, Integer::sum);
                    continue;
                }
                Integer j = idx.get(c);
                if (j == null) continue;
                outs.add(j);
                if (!c.getName().startsWith("FUN_")) named.merge(c.getName(), 1, Integer::sum);
            }
            adj.add(new ArrayList<>(outs));
            nEdges += outs.size();
            maxOut = Math.max(maxOut, outs.size());
        }
        // entry: the ELF entry function ("entry"), else the first external entry point
        Function entry = null;
        List<Function> eps = new ArrayList<>();
        AddressIterator it = p.getSymbolTable().getExternalEntryPointIterator();
        while (it.hasNext()) {
            Function f = resolve(fm.getFunctionAt(it.next()));
            if (f != null && idx.containsKey(f)) eps.add(f);
        }
        for (Function f : eps) if (f.getName().equals("entry")) { entry = f; break; }
        if (entry == null && !eps.isEmpty()) entry = eps.get(0);
        int depth = 0, reach = 0;
        if (entry != null) {
            int[] dist = new int[fs.size()];
            Arrays.fill(dist, -1);
            ArrayDeque<Integer> dq = new ArrayDeque<>();
            int e = idx.get(entry);
            dist[e] = 0;
            dq.add(e);
            while (!dq.isEmpty()) {
                int u = dq.poll();
                reach++;
                depth = Math.max(depth, dist[u]);
                for (int v : adj.get(u)) if (dist[v] < 0) { dist[v] = dist[u] + 1; dq.add(v); }
            }
        }
        o.append(",\"callgraph\":{\"n_functions\":").append(fs.size()).append(",\"n_thunks\":").append(nThunk)
            .append(",\"n_external\":").append(nExt).append(",\"n_named\":").append(nNamed)
            .append(",\"n_edges\":").append(nEdges).append(",\"max_out\":").append(maxOut)
            .append(",\"n_entry_points\":").append(eps.size())
            .append(",\"entry\":").append(entry == null ? "null" : q(entry.getName()))
            .append(",\"depth\":").append(depth).append(",\"n_reachable\":").append(reach)
            .append(",\"extern_calls\":").append(counter(ext))
            .append(",\"named_calls\":").append(counter(named)).append('}');

        // ---- P-code op histogram (S8b), all instructions
        Map<String, Integer> pc = new TreeMap<>();
        int nIns = 0;
        InstructionIterator ii = listing.getInstructions(true);
        while (ii.hasNext()) {
            Instruction ins = ii.next();
            nIns++;
            for (PcodeOp op : ins.getPcode()) pc.merge(op.getMnemonic(), 1, Integer::sum);
        }
        o.append(",\"n_instructions\":").append(nIns).append(",\"pcode_hist\":").append(counter(pc));

        // ---- P-code op 3-grams inside each function body (SB4), top MAX_NGRAMS by count
        Map<String, Integer> ng = new HashMap<>();
        FunctionIterator fit = fm.getFunctions(true);
        while (fit.hasNext()) {
            Function f = fit.next();
            if (f.isExternal() || f.isThunk()) continue;
            String g1 = null, g2 = null;
            InstructionIterator fi = listing.getInstructions(f.getBody(), true);
            while (fi.hasNext()) {
                for (PcodeOp op : fi.next().getPcode()) {
                    String g3 = op.getMnemonic();
                    if (g1 != null) ng.merge(g1 + " " + g2 + " " + g3, 1, Integer::sum);
                    g1 = g2;
                    g2 = g3;
                }
            }
        }
        List<Map.Entry<String, Integer>> ngl = new ArrayList<>(ng.entrySet());
        ngl.sort((u, v) -> {
            int cmp = Integer.compare(v.getValue(), u.getValue());
            return cmp != 0 ? cmp : u.getKey().compareTo(v.getKey());
        });
        Map<String, Integer> ngTop = new LinkedHashMap<>();
        for (int i = 0; i < Math.min(MAX_NGRAMS, ngl.size()); i++) ngTop.put(ngl.get(i).getKey(), ngl.get(i).getValue());
        o.append(",\"pcode_ngrams\":").append(counter(ngTop)).append(",\"n_pcode_ngram_types\":").append(ng.size());

        // ---- string references per function (S8d): defined strings, references to them from code
        Map<Function, List<String>> sref = new LinkedHashMap<>();
        int nStr = 0, nStrRef = 0;
        DataIterator di = listing.getDefinedData(true);
        ReferenceManager rm = p.getReferenceManager();
        while (di.hasNext()) {
            Data d = di.next();
            if (!d.hasStringValue()) continue;
            nStr++;
            Object v = d.getValue();
            if (v == null) continue;
            String s = v.toString();
            if (s.length() > MAX_STR_LEN) s = s.substring(0, MAX_STR_LEN);
            Set<Function> seen = new HashSet<>();
            for (Reference r : rm.getReferencesTo(d.getAddress())) {
                Function f = fm.getFunctionContaining(r.getFromAddress());
                if (f == null || !seen.add(f)) continue;
                nStrRef++;
                List<String> l = sref.get(f);
                if (l == null) {
                    if (sref.size() >= MAX_STR_FN) continue;
                    l = new ArrayList<>();
                    sref.put(f, l);
                }
                if (l.size() < MAX_STR_PER_FN) l.add(s);
            }
        }
        o.append(",\"n_strings\":").append(nStr).append(",\"n_string_refs\":").append(nStrRef)
            .append(",\"string_refs\":[");
        boolean f1 = true;
        List<Map.Entry<Function, List<String>>> sl = new ArrayList<>(sref.entrySet());
        sl.sort((x, y) -> x.getKey().getEntryPoint().compareTo(y.getKey().getEntryPoint()));
        for (Map.Entry<Function, List<String>> e : sl) {
            if (!f1) o.append(',');
            f1 = false;
            o.append("{\"fn\":").append(q(e.getKey().getName())).append(",\"s\":[");
            boolean f2 = true;
            for (String s : e.getValue()) { if (!f2) o.append(','); f2 = false; o.append(q(s)); }
            o.append("]}");
        }
        o.append(']');

        // ---- decompiled C (S8a): entry + topN largest functions
        List<Function> bySize = new ArrayList<>(fs);
        bySize.sort((x, y) -> Long.compare(y.getBody().getNumAddresses(), x.getBody().getNumAddresses()));
        List<Function> pick = new ArrayList<>();
        if (entry != null) pick.add(entry);
        for (Function f : bySize) {
            if (pick.size() >= topn + (entry == null ? 0 : 1)) break;
            if (!pick.contains(f)) pick.add(f);
        }
        long tAnalysisDone = System.currentTimeMillis();
        DecompInterface dec = new DecompInterface();
        dec.openProgram(p);
        o.append(",\"functions\":[");
        boolean f3 = true;
        for (Function f : pick) {
            long t = System.currentTimeMillis();
            String c = "", err = "";
            try {
                DecompileResults r = dec.decompileFunction(f, dto, monitor);
                if (r != null && r.decompileCompleted()) c = r.getDecompiledFunction().getC();
                else err = r == null ? "null" : r.getErrorMessage();
            } catch (Exception ex) {
                err = ex.toString();
            }
            if (!f3) o.append(',');
            f3 = false;
            o.append("{\"name\":").append(q(f.getName())).append(",\"is_entry\":").append(f == entry)
                .append(",\"size\":").append(f.getBody().getNumAddresses())
                .append(",\"ms\":").append(System.currentTimeMillis() - t)
                .append(",\"err\":").append(q(err == null ? "" : err)).append(",\"c\":").append(q(c)).append('}');
        }
        dec.dispose();
        o.append("],\"script_ms\":").append(System.currentTimeMillis() - t0)
            .append(",\"decompile_ms\":").append(System.currentTimeMillis() - tAnalysisDone).append('}');
        try (Writer w = new OutputStreamWriter(new FileOutputStream(a[0]), "UTF-8")) {
            w.write(o.toString());
        }
    }
}

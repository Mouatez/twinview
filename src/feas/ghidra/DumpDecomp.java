// Headless post-script: decompile the entry function and the N largest functions, write JSON lines.
// args: <out.jsonl> <N> <timeout_s>
import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.*;
import ghidra.program.model.listing.*;
import ghidra.program.model.address.*;
import java.io.*;
import java.util.*;

public class DumpDecomp extends GhidraScript {
    private static String esc(String s) {
        StringBuilder b = new StringBuilder();
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') b.append('\\').append(c);
            else if (c == '\n') b.append("\\n");
            else if (c < 0x20 || c > 0x7e) b.append(' ');
            else b.append(c);
        }
        return b.toString();
    }

    @Override
    public void run() throws Exception {
        String[] a = getScriptArgs();
        int n = Integer.parseInt(a[1]);
        int to = Integer.parseInt(a[2]);
        List<Function> fs = new ArrayList<>();
        for (Function f : currentProgram.getFunctionManager().getFunctions(true)) {
            if (!f.isThunk() && !f.isExternal()) fs.add(f);
        }
        fs.sort((x, y) -> Long.compare(y.getBody().getNumAddresses(), x.getBody().getNumAddresses()));
        List<Function> pick = new ArrayList<>();
        AddressIterator eps = currentProgram.getSymbolTable().getExternalEntryPointIterator();
        while (eps.hasNext()) {
            Function f = currentProgram.getFunctionManager().getFunctionAt(eps.next());
            if (f != null && !pick.contains(f)) pick.add(f);
        }
        for (Function f : fs) { if (pick.size() >= n + 1) break; if (!pick.contains(f)) pick.add(f); }
        DecompInterface d = new DecompInterface();
        d.openProgram(currentProgram);
        try (PrintWriter w = new PrintWriter(new FileWriter(a[0]))) {
            w.println("{\"n_functions\":" + fs.size() + "}");
            for (Function f : pick) {
                long t = System.currentTimeMillis();
                DecompileResults r = d.decompileFunction(f, to, monitor);
                String c = (r != null && r.decompileCompleted()) ? r.getDecompiledFunction().getC() : "";
                w.println("{\"name\":\"" + esc(f.getName()) + "\",\"size\":" + f.getBody().getNumAddresses()
                    + ",\"ms\":" + (System.currentTimeMillis() - t) + ",\"c\":\"" + esc(c) + "\"}");
            }
        }
        d.dispose();
    }
}

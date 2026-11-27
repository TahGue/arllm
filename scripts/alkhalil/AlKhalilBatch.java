// Batch driver for AlKhalil Morpho Sys 2 (GPL v3, see data/licenses.yaml: alkhalil).
//
// Reads one word per line (UTF-8) on stdin. For each input line i it prints one TSV line per
// analysis, in the analyzer's order:
//   i  rank  priority  root  lemma  stem  patternStem  patternLemma  pos  voweled  proclitic  enclitic
// and "i  -1" when there is no analysis. Built and run by scripts/score_alkhalil.py.

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;

import net.oujda_nlp_team.AlKhalil2Analyzer;
import net.oujda_nlp_team.entity.Result;
import net.oujda_nlp_team.entity.ResultList;

public class AlKhalilBatch {
    private static String clean(String s) {
        return s == null ? "" : s.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ');
    }

    public static void main(String[] args) throws Exception {
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        PrintWriter out = new PrintWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8));
        AlKhalil2Analyzer analyzer = AlKhalil2Analyzer.getInstance();
        String line;
        int i = 0;
        while ((line = in.readLine()) != null) {
            String word = line.trim();
            int rank = 0;
            if (!word.isEmpty()) {
                ResultList rsl = analyzer.processToken(word);
                for (Result r : rsl.getAllResults()) {
                    out.println(i + "\t" + rank + "\t" + clean(r.getPriority()) + "\t" + clean(r.getRoot())
                        + "\t" + clean(r.getLemma()) + "\t" + clean(r.getStem())
                        + "\t" + clean(r.getPatternStem()) + "\t" + clean(r.getPatternLemma())
                        + "\t" + clean(r.getPartOfSpeech()) + "\t" + clean(r.getVoweledWord())
                        + "\t" + clean(r.getProclitic()) + "\t" + clean(r.getEnclitic()));
                    rank++;
                }
            }
            if (rank == 0) {
                out.println(i + "\t-1");
            }
            i++;
        }
        out.flush();
    }
}

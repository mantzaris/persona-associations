import java.io.File;
import java.util.HashMap;
import javax.xml.parsers.DocumentBuilderFactory;
import org.gephi.graph.api.Column;
import org.gephi.graph.api.GraphController;
import org.gephi.graph.api.Table;
import org.gephi.io.importer.api.ImportController;
import org.gephi.io.processor.plugin.DefaultProcessor;
import org.gephi.project.api.ProjectController;
import org.openide.util.Lookup;
import org.w3c.dom.Element;

/** Compare the scientific weights and signed AB-minus-BA fields with the actual Gephi-imported graph. */
class Phase6GephiAudit {
    static Column column(Table table, String title) {
        for (Column col : table) if (col.getTitle().equals(title)) return col;
        throw new IllegalStateException("Unrecognized native column " + title);
    }

    public static void main(String[] args) throws Exception {
        var file = new File(args[0]);
        var factory = DocumentBuilderFactory.newInstance();
        factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
        var xml = factory.newDocumentBuilder().parse(file);
        var edges = xml.getElementsByTagName("edge");
        var scientific = new HashMap<String, double[]>();
        for (int i=0; i<edges.getLength(); i++) {
            var edge = (Element)edges.item(i);
            var signed = (Element)edge.getElementsByTagName("attvalue").item(0);
            var key = edge.getAttribute("source") + "/" + edge.getAttribute("target");
            scientific.put(key, new double[]{Double.parseDouble(edge.getAttribute("weight")),
                    Double.parseDouble(signed.getAttribute("value"))});
        }
        var pc = Lookup.getDefault().lookup(ProjectController.class);
        pc.newProject();
        var workspace = pc.getCurrentWorkspace();
        var importer = Lookup.getDefault().lookup(ImportController.class);
        importer.process(importer.importFile(file), new DefaultProcessor(), workspace);
        var model = Lookup.getDefault().lookup(GraphController.class).getGraphModel(workspace);
        var graph = model.getDirectedGraph();
        var delta = column(model.getEdgeTable(), "AB minus BA");
        var term = column(model.getNodeTable(), "community");
        var reference = column(model.getNodeTable(), "reference_community");
        if (graph.getNodeCount()!=Integer.parseInt(args[1]) || graph.getEdgeCount()!=Integer.parseInt(args[2]))
            throw new IllegalStateException("Different native counts");
        for (var edge : graph.getEdges()) {
            var key = edge.getSource().getId() + "/" + edge.getTarget().getId();
            var orig = scientific.remove(key);
            if (!edge.isDirected() || orig==null || edge.getSource()==edge.getTarget()
                    || Math.abs(edge.getWeight()-orig[0]) > 1e-22+2e-6*Math.abs(orig[0])
                    || Math.abs(((Number)edge.getAttribute(delta)).doubleValue()-orig[1])>1e-13)
                throw new IllegalStateException("Native weight, sign or direction differs at " + key);
        }
        for (var n : graph.getNodes()) if (n.getLabel().isEmpty() || n.getAttribute(term)==null || n.getAttribute(reference)==null)
            throw new IllegalStateException("Lost concept or community");
        if (!scientific.isEmpty()) throw new IllegalStateException("Unimported links");
        System.out.println("Imported and verified " + graph.getNodeCount() + " concepts, " + graph.getEdgeCount() + " directed weights and signed changes.");
        System.exit(0);
    }
}

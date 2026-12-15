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

/** Read back all directed scientific entries, including measured self-associations. */
class Phase7GephiAudit {
    static Column find(Table table, String title) {
        for (var c : table) if (title.equals(c.getTitle())) return c;
        throw new IllegalStateException("Missing native column " + title);
    }
    public static void main(String[] args) throws Exception {
        var path = new File(args[0]);
        var factory = DocumentBuilderFactory.newInstance();
        factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
        var document = factory.newDocumentBuilder().parse(path);
        var expected = new HashMap<String, double[]>();
        var edges = document.getElementsByTagName("edge");
        for (int i=0; i<edges.getLength(); i++) {
            var e=(Element)edges.item(i);
            var v=e.getElementsByTagName("attvalue");
            expected.put(e.getAttribute("source")+"/"+e.getAttribute("target"),
                new double[]{Double.parseDouble(e.getAttribute("weight")),
                    Double.parseDouble(((Element)v.item(0)).getAttribute("value")),
                    Double.parseDouble(((Element)v.item(1)).getAttribute("value"))});
        }
        var pc=Lookup.getDefault().lookup(ProjectController.class);
        pc.newProject();
        var ws=pc.getCurrentWorkspace();
        var importer=Lookup.getDefault().lookup(ImportController.class);
        importer.process(importer.importFile(path),new DefaultProcessor(),ws);
        var model=Lookup.getDefault().lookup(GraphController.class).getGraphModel(ws);
        var graph=model.getDirectedGraph();
        var ds=find(model.getEdgeTable(),"signed_change");
        var ap=find(model.getEdgeTable(),"absolute_probability");
        var sr=find(model.getNodeTable(),"source_role");
        var tr=find(model.getNodeTable(),"destination_role");
        int loops=0;
        if (graph.getNodeCount()!=Integer.parseInt(args[1]) || graph.getEdgeCount()!=Integer.parseInt(args[2]))
            throw new IllegalStateException("Native node or directed edge count differs");
        for(var e:graph.getEdges()){
            var key=e.getSource().getId()+"/"+e.getTarget().getId();
            var v=expected.remove(key);
            if(e.getSource()==e.getTarget())loops++;
            if(!e.isDirected() || v==null || Math.abs(e.getWeight()-v[0])>1e-22+2e-6*Math.abs(v[0])
                    || Math.abs(((Number)e.getAttribute(ds)).doubleValue()-v[1])>1e-13
                    || Math.abs(((Number)e.getAttribute(ap)).doubleValue()-v[2])>1e-13)
                throw new IllegalStateException("Lost direction or scientific weights at "+key);
        }
        if(!expected.isEmpty() || loops!=Integer.parseInt(args[3]))throw new IllegalStateException("Missing scientific edges");
        for(var n:graph.getNodes()) if(n.getLabel().isEmpty() || n.getAttribute(sr)==null || n.getAttribute(tr)==null)
            throw new IllegalStateException("Missing concept or roles");
        System.out.println("Verified "+graph.getNodeCount()+" nodes, "+graph.getEdgeCount()+" directed edges, "+loops+" self-loops.");
        System.exit(0);
    }
}

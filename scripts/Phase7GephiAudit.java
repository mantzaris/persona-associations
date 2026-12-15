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
        factory.setNamespaceAware(true);
        factory.setFeature("http://apache.org/xml/features/disallow-doctype-decl", true);
        var document = factory.newDocumentBuilder().parse(path);
        var expectedNodes = new HashMap<String, Element>();
        var nodes = document.getElementsByTagNameNS("*","node");
        for (int i=0; i<nodes.getLength(); i++) {
            var node=(Element)nodes.item(i);
            if(expectedNodes.put(node.getAttribute("id"),node)!=null)
                throw new IllegalStateException("Duplicate GEXF node ID");
        }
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
        var imported=importer.importFile(path);
        // Retain the supplied physical layout on native import. The ordinary desktop
        // autoscale option may otherwise multiply all visual positions by a constant.
        imported.getLoader().setAutoScale(false);
        importer.process(imported,new DefaultProcessor(),ws);
        var model=Lookup.getDefault().lookup(GraphController.class).getGraphModel(ws);
        var graph=model.getDirectedGraph();
        var ds=find(model.getEdgeTable(),"signed_change");
        var ap=find(model.getEdgeTable(),"absolute_probability");
        var nodeTable=model.getNodeTable();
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
        for(var n:graph.getNodes()) {
            var node=expectedNodes.remove(n.getId().toString());
            if(node==null || !node.getAttribute("label").equals(n.getLabel()))
                throw new IllegalStateException("Lost concept label or identity at "+n.getId());
            var attributes=node.getElementsByTagNameNS("*","attvalue");
            for(int i=0;i<attributes.getLength();i++) {
                var attr=(Element)attributes.item(i);
                var key=attr.getAttribute("for");
                var value=((Number)n.getAttribute(find(nodeTable,key))).doubleValue();
                if(Double.compare(value,Double.parseDouble(attr.getAttribute("value")))!=0)
                    throw new IllegalStateException("Changed native node attribute "+key+" at "+n.getId());
            }
            var pos=(Element)node.getElementsByTagNameNS("*","position").item(0);
            var color=(Element)node.getElementsByTagNameNS("*","color").item(0);
            if(n.x()!=Float.parseFloat(pos.getAttribute("x")) || n.y()!=Float.parseFloat(pos.getAttribute("y")))
                throw new IllegalStateException("Changed native layout coordinates at "+n.getId()+": "+n.x()+", "+n.y()+" versus "+pos.getAttribute("x")+", "+pos.getAttribute("y"));
            var rgb=n.getColor();
            if(rgb.getRed()!=Integer.parseInt(color.getAttribute("r")) ||
                    rgb.getGreen()!=Integer.parseInt(color.getAttribute("g")) ||
                    rgb.getBlue()!=Integer.parseInt(color.getAttribute("b")))
                throw new IllegalStateException("Changed native role color at "+n.getId());
        }
        if(!expectedNodes.isEmpty())throw new IllegalStateException("Missing scientific nodes");
        System.out.println("Verified "+graph.getNodeCount()+" labeled nodes with numeric attributes, layout coordinates and role colors, "+graph.getEdgeCount()+" directed edges, "+loops+" self-loops.");
        System.exit(0);
    }
}

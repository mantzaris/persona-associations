import java.awt.Color;
import java.awt.Font;
import java.io.File;
import java.util.HashMap;
import javax.xml.parsers.DocumentBuilderFactory;
import org.gephi.graph.api.Column;
import org.gephi.graph.api.GraphController;
import org.gephi.graph.api.Table;
import org.gephi.io.exporter.api.ExportController;
import org.gephi.io.importer.api.ImportController;
import org.gephi.io.processor.plugin.DefaultProcessor;
import org.gephi.preview.api.PreviewController;
import org.gephi.preview.api.PreviewProperty;
import org.gephi.preview.types.EdgeColor;
import org.gephi.preview.types.DependantColor;
import org.gephi.project.api.ProjectController;
import org.openide.util.Lookup;
import org.w3c.dom.Element;

/** Independently verify signed edge, node and geometry values in the native Gephi graph model. */
class Phase8Gephi {
    static Column column(Table table, String name) {
        for (var c : table) if (c.getTitle().equals(name)) return c;
        throw new IllegalStateException(name);
    }
    static String edgeKey(String a, String b, boolean directed) {
        return directed || a.compareTo(b)<0 ? a+"/"+b : b+"/"+a;
    }
    static void check(boolean observed, String message) {
        if (!observed) throw new IllegalStateException(message);
    }
    public static void main(String[] args) throws Exception {
        var file = new File(args[0]);
        var fact = DocumentBuilderFactory.newInstance();
        fact.setNamespaceAware(true);
        fact.setFeature("http://apache.org/xml/features/disallow-doctype-decl",true);
        var xml = fact.newDocumentBuilder().parse(file);
        boolean directed = ((Element)xml.getElementsByTagNameNS("*","graph").item(0)).getAttribute("defaultedgetype").equals("directed");
        var edges = new HashMap<String, Element>();
        var ee = xml.getElementsByTagNameNS("*","edge");
        for(int i=0;i<ee.getLength();i++) {
            var e=(Element)ee.item(i);
            edges.put(edgeKey(e.getAttribute("source"),e.getAttribute("target"),directed),e);
        }
        var nodes = new HashMap<String, Element>();
        var nn=xml.getElementsByTagNameNS("*","node");
        for(int i=0;i<nn.getLength();i++) {
            var n=(Element)nn.item(i);
            nodes.put(n.getAttribute("id"),n);
        }
        var projects=Lookup.getDefault().lookup(ProjectController.class);
        projects.newProject();
        var ws=projects.getCurrentWorkspace();
        var importer=Lookup.getDefault().lookup(ImportController.class);
        var contents=importer.importFile(file);
        contents.getLoader().setAutoScale(false);
        importer.process(contents,new DefaultProcessor(),ws);
        var model=Lookup.getDefault().lookup(GraphController.class).getGraphModel(ws);
        var graph=model.getGraph();
        check(graph.getNodeCount()==nodes.size() && graph.getEdgeCount()==edges.size(),"Counts");
        boolean render=args.length>1;
        for(var e:graph.getEdges()) {
            String key=edgeKey(e.getSource().getId().toString(),e.getTarget().getId().toString(),directed);
            var expected=edges.remove(key);
            check(expected!=null && directed==e.isDirected(),"Direction "+key);
            double w=Double.parseDouble(expected.getAttribute("weight"));
            check(Math.abs(e.getWeight()-w)<1e-7,"Weight "+key);
            var av=expected.getElementsByTagNameNS("*","attvalue");
            for(int i=0;i<av.getLength();i++) {
                var v=(Element)av.item(i);
                double a=((Number)e.getAttribute(column(model.getEdgeTable(),v.getAttribute("for")))).doubleValue();
                check(Math.abs(a-Double.parseDouble(v.getAttribute("value")))<1e-12,"Edge attribute "+key);
            }
            if(render)e.setWeight(.18+2.0*Math.sqrt(Math.abs(w)));
        }
        for(var n:graph.getNodes()) {
            var expected=nodes.remove(n.getId().toString());
            check(expected!=null && expected.getAttribute("label").equals(n.getLabel()),"Label");
            var xy=(Element)expected.getElementsByTagNameNS("*","position").item(0);
            check(n.x()==Float.parseFloat(xy.getAttribute("x")) && n.y()==Float.parseFloat(xy.getAttribute("y")),"Layout");
            var cc=(Element)expected.getElementsByTagNameNS("*","color").item(0);
            var color=n.getColor();
            check(color.getRed()==Integer.parseInt(cc.getAttribute("r")) &&
                  color.getGreen()==Integer.parseInt(cc.getAttribute("g")) &&
                  color.getBlue()==Integer.parseInt(cc.getAttribute("b")),"Community color");
            var av=expected.getElementsByTagNameNS("*","attvalue");
            for(int i=0;i<av.getLength();i++) {
                var v=(Element)av.item(i);
                double a=((Number)n.getAttribute(column(model.getNodeTable(),v.getAttribute("for")))).doubleValue();
                check(Math.abs(a-Double.parseDouble(v.getAttribute("value")))<1e-10,"Node attribute");
            }
            if(render && ((Number)n.getAttribute(column(model.getNodeTable(),"visible_label"))).intValue()==0)n.setLabel("");
        }
        check(nodes.isEmpty() && edges.isEmpty(),"Round trip");
        if(render) {
            var pc=Lookup.getDefault().lookup(PreviewController.class);
            var p=pc.getModel(ws).getProperties();
            p.putValue(PreviewProperty.SHOW_NODE_LABELS,true);
            p.putValue(PreviewProperty.NODE_LABEL_FONT,new Font("DejaVu Sans",Font.PLAIN,17));
            p.putValue(PreviewProperty.NODE_LABEL_PROPORTIONAL_SIZE,false);
            p.putValue(PreviewProperty.NODE_LABEL_OUTLINE_SIZE,1.8f);
            p.putValue(PreviewProperty.NODE_LABEL_OUTLINE_COLOR,new DependantColor(Color.WHITE));
            p.putValue(PreviewProperty.EDGE_COLOR,new EdgeColor(EdgeColor.Mode.ORIGINAL));
            p.putValue(PreviewProperty.EDGE_CURVED,false);
            p.putValue(PreviewProperty.EDGE_OPACITY,50f);
            p.putValue(PreviewProperty.EDGE_RESCALE_WEIGHT,false);
            p.putValue(PreviewProperty.EDGE_THICKNESS,1.0f);
            pc.refreshPreview(ws);
            Lookup.getDefault().lookup(ExportController.class).exportFile(new File(args[1]),ws);
        }
        System.out.println("Verified "+graph.getNodeCount()+" nodes and "+graph.getEdgeCount()+" "+(directed?"directed":"undirected")+" edges with native signs, weights, attributes, colors and coordinates.");
        System.exit(0);
    }
}

import java.io.File;
import java.awt.Font;
import org.gephi.project.api.ProjectController;
import org.gephi.project.api.Workspace;
import org.gephi.io.importer.api.Container;
import org.gephi.io.importer.api.ImportController;
import org.gephi.io.processor.plugin.DefaultProcessor;
import org.gephi.io.exporter.api.ExportController;
import org.gephi.graph.api.GraphController;
import org.gephi.graph.api.DirectedGraph;
import org.gephi.preview.api.PreviewController;
import org.gephi.preview.api.PreviewModel;
import org.gephi.preview.api.PreviewProperty;
import org.openide.util.Lookup;

/** Open a released GEXF in the native Toolkit and optionally render the saved coordinates. */
class GephiAudit {
    public static void main(String[] args) throws Exception {
        ProjectController pc=Lookup.getDefault().lookup(ProjectController.class);
        pc.newProject();
        Workspace ws=pc.getCurrentWorkspace();
        ImportController importer=Lookup.getDefault().lookup(ImportController.class);
        Container container=importer.importFile(new File(args[0]));
        importer.process(container,new DefaultProcessor(),ws);
        DirectedGraph graph=Lookup.getDefault().lookup(GraphController.class).getGraphModel(ws).getDirectedGraph();
        int n=graph.getNodeCount(), m=graph.getEdgeCount();
        if(n!=Integer.parseInt(args[1]) || m!=Integer.parseInt(args[2]))throw new IllegalStateException("Import counts differ");
        var table=Lookup.getDefault().lookup(GraphController.class).getGraphModel(ws).getEdgeTable();
        org.gephi.graph.api.Column delta=null;
        for(var column:table){if(column.getTitle().equalsIgnoreCase("B_minus_A"))delta=column;}
        if(delta==null)throw new IllegalStateException("Signed difference column was lost");
        for(var e:graph.getEdges()){
            if(!e.isDirected() || e.getSource()==e.getTarget() || e.getAttribute(delta)==null)
                throw new IllegalStateException("Export lost direction, term or sign");
        }
        if(args.length>3){
            PreviewController preview=Lookup.getDefault().lookup(PreviewController.class);
            PreviewModel model=preview.getModel(ws);
            model.getProperties().putValue(PreviewProperty.SHOW_NODE_LABELS,true);
            model.getProperties().putValue(PreviewProperty.NODE_LABEL_FONT,new Font("SansSerif",Font.PLAIN,9));
            model.getProperties().putValue(PreviewProperty.NODE_LABEL_PROPORTIONAL_SIZE,false);
            model.getProperties().putValue(PreviewProperty.EDGE_CURVED,true);
            model.getProperties().putValue(PreviewProperty.EDGE_OPACITY,35F);
            model.getProperties().putValue(PreviewProperty.EDGE_THICKNESS,1.0F);
            preview.refreshPreview(ws);
            ExportController exporter=Lookup.getDefault().lookup(ExportController.class);
            exporter.exportFile(new File(args[3]+".svg"),ws);
            exporter.exportFile(new File(args[3]+".pdf"),ws);
        }
        System.out.println("Verified "+n+" named nodes and "+m+" directed weighted edges in "+args[0]);
        System.exit(0);
    }
}

import java.awt.Font;
import java.awt.Color;
import org.gephi.preview.types.DependantColor;
import java.awt.geom.Rectangle2D;
import java.io.File;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Set;
import org.gephi.graph.api.Column;
import org.gephi.graph.api.GraphController;
import org.gephi.graph.api.Node;
import org.gephi.graph.api.Table;
import org.gephi.io.exporter.api.ExportController;
import org.gephi.io.importer.api.ImportController;
import org.gephi.io.processor.plugin.DefaultProcessor;
import org.gephi.preview.api.PreviewController;
import org.gephi.preview.api.PreviewProperty;
import org.gephi.project.api.ProjectController;
import org.openide.util.Lookup;

/** Render the Phase 6 GEXF at its saved coordinates in the native Gephi engine. */
class Phase6GephiPreview {
    static double value(Node node, Column column) {
        return ((Number) node.getAttribute(column)).doubleValue();
    }

    static Column byTitle(Table table, String title) {
        for (var column : table) {
            if (column.getTitle().equals(title)) return column;
        }
        throw new IllegalStateException("Missing measured node attribute " + title);
    }

    public static void main(String[] args) throws Exception {
        var projects = Lookup.getDefault().lookup(ProjectController.class);
        projects.newProject();
        var workspace = projects.getCurrentWorkspace();
        var importer = Lookup.getDefault().lookup(ImportController.class);
        importer.process(importer.importFile(new File(args[0])), new DefaultProcessor(), workspace);
        var graphModel = Lookup.getDefault().lookup(GraphController.class).getGraphModel(workspace);
        var graph = graphModel.getDirectedGraph();
        if (graph.getNodeCount() != Integer.parseInt(args[2])) throw new IllegalStateException("Node count differs");
        var columns = graphModel.getNodeTable();
        Column xc = byTitle(columns, "x"), yc = byTitle(columns, "y");
        Column incoming = byTitle(columns, "incoming");
        Column referenceIncoming = byTitle(columns, "neutral_incoming");
        var nodes = new ArrayList<Node>();
        for (var node : graph.getNodes()) {
            node.setX((float) (565 * value(node, xc)));
            node.setY((float) (565 * value(node, yc)));
            node.setSize((float) (6.0 + 4.0 * Math.min(3, Math.sqrt(value(node, incoming)))));
            nodes.add(node);
        }
        var core = Set.of("banana", "fruit", "key", "lock", "chef", "kitchen", "piano", "music", "river", "trust", "memory", "uncertainty");
        nodes.sort(Comparator.comparing((Node n) -> !core.contains(n.getLabel()))
                .thenComparing((Node n) -> -value(n, referenceIncoming)).thenComparing(Node::getLabel));
        Font font = new Font("SansSerif", Font.BOLD, 22);
        var fontContext = new java.awt.font.FontRenderContext(null, true, true);
        var occupied = new ArrayList<Rectangle2D>();
        for (var node : nodes) {
            double width = 12 + font.getStringBounds(node.getLabel(), fontContext).getWidth();
            var label = new Rectangle2D.Double(node.x() - width / 2, node.y() - 16, width, 32);
            if (occupied.size() < 36 && occupied.stream().noneMatch(label::intersects)) {
                occupied.add(label);
            } else {
                node.setLabel("");
            }
        }
        var preview = Lookup.getDefault().lookup(PreviewController.class);
        var properties = preview.getModel(workspace).getProperties();
        boolean dense = args[3].equals("full");
        properties.putValue(PreviewProperty.SHOW_NODE_LABELS, true);
        properties.putValue(PreviewProperty.NODE_LABEL_FONT, font);
        properties.putValue(PreviewProperty.NODE_LABEL_PROPORTIONAL_SIZE, false);
        properties.putValue(PreviewProperty.NODE_LABEL_OUTLINE_SIZE, 1.4F);
        properties.putValue(PreviewProperty.NODE_LABEL_OUTLINE_COLOR, new DependantColor(Color.WHITE));
        properties.putValue(PreviewProperty.NODE_LABEL_OUTLINE_OPACITY, 95F);
        properties.putValue(PreviewProperty.ARROW_SIZE, dense ? 3.0F : 3.4F);
        properties.putValue(PreviewProperty.EDGE_CURVED, true);
        properties.putValue(PreviewProperty.EDGE_OPACITY, dense ? 23F : 60F);
        properties.putValue(PreviewProperty.EDGE_RESCALE_WEIGHT, false);
        properties.putValue(PreviewProperty.EDGE_THICKNESS, dense ? 2.0F : 2.55F);
        preview.refreshPreview(workspace);
        Lookup.getDefault().lookup(ExportController.class).exportFile(new File(args[1]), workspace);
        System.out.println("Rendered dense native preview with " + graph.getNodeCount() + " nodes, "
                + graph.getEdgeCount() + " directed edges and " + occupied.size() + " placed labels");
        System.exit(0);
    }
}

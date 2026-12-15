import java.util.Arrays;
import org.gephi.preview.api.PreviewController;
import org.gephi.preview.api.PreviewProperty;
import org.gephi.preview.types.EdgeColor;
import org.gephi.project.api.ProjectController;
import org.gephi.project.api.Workspace;
import org.gephi.project.api.WorkspaceListener;
import org.openide.util.Lookup;

/** Use the Phase 6 fixed-coordinate renderer with the scientific edge colors on signed graphs. */
class Phase7GephiPreview {
    public static void main(String[] args) throws Exception {
        if (args.length != 5) throw new IllegalArgumentException("Expected graph, SVG, nodes, density, color mode");
        if (args[4].equals("signed")) {
            var projects = Lookup.getDefault().lookup(ProjectController.class);
            var preview = Lookup.getDefault().lookup(PreviewController.class);
            projects.addWorkspaceListener(new WorkspaceListener() {
                public void select(Workspace workspace) {
                    var properties = preview.getModel(workspace).getProperties();
                    properties.putValue(PreviewProperty.EDGE_COLOR, new EdgeColor(EdgeColor.Mode.ORIGINAL));
                }
                public void initialize(Workspace workspace) {}
                public void unselect(Workspace workspace) {}
                public void close(Workspace workspace) {}
                public void disable() {}
            });
        }
        Phase6GephiPreview.main(Arrays.copyOf(args, 4));
    }
}

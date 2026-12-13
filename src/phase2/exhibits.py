from .export import legacy
def run(stage,opts,device):
    if opts and opts[0]=="legacy":return legacy()
    from .atlas import build
    build()
    from .plots import build as make_plots
    make_plots()

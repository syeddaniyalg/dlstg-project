from dlstg.data.sources import ami, icsi, notsofar, voxconverse

REGISTRY = {module.NAME: module for module in (ami, icsi, notsofar, voxconverse)}

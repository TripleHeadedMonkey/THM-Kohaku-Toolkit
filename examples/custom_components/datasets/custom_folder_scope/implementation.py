"""Delegate image discovery and sidecar loading to native Kohaku."""
from kohakumoss_data.sources.folder import FolderSource

def build_source(path,txt_as="nl",recursive=True):
    return FolderSource(path,recursive=recursive,txt_as=txt_as)

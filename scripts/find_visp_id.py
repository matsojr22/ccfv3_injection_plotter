"""
Script to find the correct annotation ID for VISp (structure ID 385) in CCFv3.
"""
import requests
import json
import numpy as np
import nrrd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / 'data'
ANNOTATION_FILE = DATA_DIR / 'annotation_25.nrrd'

def get_structure_info():
    """Get structure information from Allen Brain Atlas API."""
    print("Querying Allen Brain Atlas API for VISp structure...")
    
    # Query for VISp structure
    url = 'https://api.brain-map.org/api/v2/data/Structure/query.json'
    params = {
        'criteria': '[graph_id$eq1][acronym$eqVISp]',
        'include': 'structure_sets'
    }
    
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if data.get('success') and data.get('msg'):
            structure = data['msg'][0]
            print(f"\nFound VISp structure:")
            print(f"  Name: {structure.get('name')}")
            print(f"  Acronym: {structure.get('acronym')}")
            print(f"  Structure ID: {structure.get('id')}")
            print(f"  Graph ID: {structure.get('graph_id')}")
            return structure
        else:
            print("No VISp structure found in API response")
            return None
    except Exception as e:
        print(f"Error querying API: {e}")
        return None

def find_annotation_id_for_structure(structure_id, annotation_data):
    """Find annotation ID that corresponds to a structure ID.
    
    Note: This is a simplified approach. The actual mapping requires
    the structure ontology file which maps database IDs to structure IDs.
    """
    # First, check if structure_id exists directly in annotation
    count = np.sum(annotation_data == structure_id)
    if count > 0:
        print(f"\nStructure ID {structure_id} found directly in annotation: {count} voxels")
        return structure_id
    
    print(f"\nStructure ID {structure_id} not found directly in annotation.")
    print("Note: CCFv3 annotation files use database IDs, not structure graph IDs.")
    print("You may need to download the structure ontology to map IDs correctly.")
    
    return None

def check_visual_cortex_ids(annotation_data):
    """Check all visual cortex related IDs in the annotation."""
    print("\nChecking visual cortex region IDs (300-400 range)...")
    unique_ids = np.unique(annotation_data)
    visual_ids = [uid for uid in unique_ids if 300 <= uid <= 400 and uid > 0]
    
    print(f"\nFound {len(visual_ids)} visual cortex IDs:")
    for vid in sorted(visual_ids):
        count = np.sum(annotation_data == vid)
        print(f"  ID {vid}: {count:,} voxels")
    
    return visual_ids

def main():
    print("=" * 60)
    print("Finding VISp Annotation ID")
    print("=" * 60)
    
    # Load annotation file
    if not ANNOTATION_FILE.exists():
        print(f"Error: Annotation file not found: {ANNOTATION_FILE}")
        return
    
    print(f"\nLoading annotation file: {ANNOTATION_FILE}")
    annotation_data, header = nrrd.read(str(ANNOTATION_FILE))
    print(f"Annotation shape: {annotation_data.shape}")
    
    # Get structure info from API
    structure = get_structure_info()
    
    if structure:
        structure_id = structure.get('id')
        print(f"\nStructure ID from API: {structure_id}")
        
        # Check if this ID exists in annotation
        annotation_id = find_annotation_id_for_structure(structure_id, annotation_data)
    
    # Check visual cortex IDs
    visual_ids = check_visual_cortex_ids(annotation_data)
    
    print("\n" + "=" * 60)
    print("Recommendation:")
    print("=" * 60)
    print("The annotation file uses database IDs, not structure graph IDs.")
    print("To find the correct VISp annotation ID, you may need to:")
    print("1. Download the structure ontology JSON file")
    print("2. Use it to map structure ID 385 to the annotation ID")
    print("3. Or check the Allen Brain Atlas 3D viewer to see what ID VISp uses")
    print("=" * 60)

if __name__ == '__main__':
    main()


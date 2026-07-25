import os
import pandas as pd
import numpy as np
from alerce.core import Alerce

class ZTFDataLoader:
    """
    This is a data loader for fetching and preprocessing ZTF light
    curve data via the ALeRCE API for low-latency anomaly detection.
    """
    def __init__(self, output_dir="../data"):
        self.alerce=Alerce()
        self.output_dir=output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def fetch_known_class(self, class_name="E", max_objects=100):
        """
        fetch light curves for a specific class of stars(e.g., 'E' for Eclipsing Binaries).
        Returns a DataFrame of extracted light curve features.
        """
        print(f"[+] Querying ALeRCE for class '{class_name}' (Limit: {max_objects})...")
        #query metadata for specified stellar class
        objects=self.alerce.query_objects(
            classifier="lc_classifier",
            class_name=class_name,
            probability=0.8,
            page_size=max_objects,
            format="pandas"
        )
        feature_list=[]
        print(f"[+] processing {len(objects)} light curves into feature vectors...")
        for idx, oid in enumerate(objects['oid']):
            try:
                #fetch time-series detections for object
                detections=self.alerce.query_detections(oid=oid, format="pandas")
                if detections.empty:
                    continue
                features={
                    'oid':oid,
                    'mag-mean':detections['magpsf'].mean(),
                    'mag-std':detections['magpsf'].std(),
                    'mag-min':detections['magpsf'].min(),
                    'mag-max':detections['magpsf'].max(),
                    'n_detections':len(detections),
                    'time-span': detections['mjd'].max()-detections['mjd'].min()
                
                }
                feature_list.append(features)
            except Exception as e:
                print(f"[-]Error fetching {oid}:{e}")
                continue
        df_features=pd.DataFrame(feature_list).fillna(0)
        output_dir = os.path.join(os.path.dirname(__file__), "..", "data")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "ztf_E_features.csv")
        df_features.to_csv(output_path, index=False)
        print(f"[✓] Features successfully saved to {output_path}")
        
        return df_features
if __name__ =="__main__":
    loader=ZTFDataLoader(output_dir="data")
    df=loader.fetch_known_class(class_name="E", max_objects=50)
    print(df.head())
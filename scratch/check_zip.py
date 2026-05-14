import zipfile
import os

for zip_name in ["EuroSAT_RGB.zip", "EuroSAT_MS.zip"]:
    if os.path.exists(zip_name):
        print(f"Listing {zip_name}:")
        with zipfile.ZipFile(zip_name, 'r') as z:
            names = z.namelist()
            print(f"Total files: {len(names)}")
            for name in names[:10]:
                print(f"  {name}")
    else:
        print(f"{zip_name} not found")

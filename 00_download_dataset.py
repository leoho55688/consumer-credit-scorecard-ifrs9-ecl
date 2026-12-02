import kagglehub

# Download latest version
path = kagglehub.dataset_download("wordsforthewise/lending-club", output_dir="./csv")

print("Path to dataset files:", path)
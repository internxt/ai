import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
import matplotlib.pyplot as plt

df = pd.read_csv("enron_filtered.csv")
texts = df["text"].values

vectorizer = TfidfVectorizer(max_features=500)  # Limitar las características para reducir la dimensionalidad
data = vectorizer.fit_transform(texts).toarray()
data = torch.tensor(data, dtype=torch.float32)

data = (data - data.mean(axis=0)) / data.std(axis=0)

class Generator(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self, input_dim):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)

input_dim = data.shape[1]
latent_dim = 10  # Dimensión del espacio latente

generator = Generator(latent_dim, input_dim)
discriminator = Discriminator(input_dim)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
generator = generator.to(device)
discriminator = discriminator.to(device)

lr = 0.0002
b1 = 0.5
b2 = 0.999

optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(b1, b2))
optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(b1, b2))

adversarial_loss = nn.BCELoss()

num_epochs = 500
batch_size = 128
real_label = 1.0
fake_label = 0.0

data_loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True)

for epoch in range(num_epochs):
    for i, real_data in enumerate(data_loader):
        real_data = real_data.to(device)

        optimizer_D.zero_grad()

        real_validity = discriminator(real_data)
        real_loss = adversarial_loss(real_validity, torch.ones_like(real_validity).to(device))

        z = torch.randn(real_data.size(0), latent_dim).to(device)
        fake_data = generator(z)
        fake_validity = discriminator(fake_data)
        fake_loss = adversarial_loss(fake_validity, torch.zeros_like(fake_validity).to(device))

        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()

        # Entrenar Generador
        optimizer_G.zero_grad()

        z = torch.randn(real_data.size(0), latent_dim).to(device)
        fake_data = generator(z)
        validity = discriminator(fake_data)
        g_loss = adversarial_loss(validity, torch.ones_like(validity).to(device))

        g_loss.backward()
        optimizer_G.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}/{num_epochs}, D loss: {d_loss.item()}, G loss: {g_loss.item()}")


z = torch.randn(len(data), latent_dim).to(device)
generated_data = generator(z).detach().cpu().numpy()

kmeans = KMeans(n_clusters=4, random_state=42)
cluster_labels = kmeans.fit_predict(generated_data)

if 'category' in df.columns:
    true_labels = df['category'].factorize()[0]
    silhouette = silhouette_score(data, cluster_labels)
    ari = adjusted_rand_score(true_labels, cluster_labels)
    print(f"Silhouette Score: {silhouette}")
    print(f"Adjusted Rand Index: {ari}")


from sklearn.decomposition import PCA

pca = PCA(n_components=2)
reduced_data = pca.fit_transform(data.numpy())
plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=cluster_labels, cmap='viridis', alpha=0.5)
plt.title("Clustering con GAN (Dataset Enron)")
plt.show()

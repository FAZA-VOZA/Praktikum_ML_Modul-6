export interface ModelSpec {
  id: 'task1' | 'task2' | 'task3' | 'bonus';
  taskLabel: string;
  title: string;
  dataset: string;
  framework: string;
  backbone: string;
  split: string;
  augmentation: string;
  lossAndOptimizer: string;
  hyperparams: Array<{ key: string; value: string }>;
  pipelineSteps: string[];
  codeExcerpt: string;
  webDeploymentNote: string;
}

export const MODULE5_SPECS: ModelSpec[] = [
  {
    id: 'task1',
    taskLabel: 'Task 1',
    title: 'Image Classification',
    dataset: 'citra.zip (folder per kelas)',
    framework: 'TensorFlow / Keras → TensorFlow.js',
    backbone: 'MobileNetV2 (ImageNet, frozen base)',
    split: '70% Train / 15% Val / 15% Test (seed=42)',
    augmentation: 'RandomFlip, RandomRotation(0.08), RandomZoom(0.15), RandomContrast(0.1)',
    lossAndOptimizer: 'Binary/Categorical Crossentropy · Adam (1e-3)',
    hyperparams: [
      { key: 'Ukuran input', value: '224 × 224 × 3' },
      { key: 'Batch size', value: '32' },
      { key: 'Epochs', value: '15 (EarlyStopping patience=4)' },
      { key: 'Head', value: 'GAP2D → Dropout(0.3) → Dense' },
      { key: 'Preprocessing', value: 'mobilenet_v2.preprocess_input' },
    ],
    pipelineSteps: [
      'Ekstrak citra.zip lalu hapus file korup atau ekstensi tidak valid menggunakan tf.io.decode_image.',
      'Bagi dataset secara acak terstruktur ke folder train (70%), val (15%), dan test (15%) dengan SEED = 42.',
      'Terapkan layer data augmentation secara online langsung di dalam graph model Keras.',
      'Bekukan (freeze) backbone MobileNetV2 ImageNet lalu latih head GlobalAveragePooling2D + Dropout(0.3) + Dense.',
      'Evaluasi test accuracy, confusion matrix, classification report, serta prediksi 10 sampel gambar acak.',
    ],
    codeExcerpt: `base_model = MobileNetV2(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
base_model.trainable = False
x = data_augmentation(inputs)
x = layers.Lambda(preprocess_input)(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)`,
    webDeploymentNote:
      'Menjalankan bobot asli pre-trained MobileNetV2 v2 langsung di browser melalui @tensorflow-models/mobilenet, dilengkapi Transfer Learning Head interaktif yang dilatih pada embedding 1280 dimensi secara live.',
  },
  {
    id: 'task2',
    taskLabel: 'Task 2',
    title: 'Text Classification',
    dataset: 'teks.csv (cleaned_review → sentiments)',
    framework: 'PyTorch + HuggingFace → TF.js Neural Head',
    backbone: 'bert-base-uncased (12-layer Transformer)',
    split: '70% Train / 15% Val / 15% Test (stratified)',
    augmentation: 'random_adjacent_swap pada 25% kelas negative',
    lossAndOptimizer: 'Class-weighted CrossEntropyLoss · AdamW (2e-5)',
    hyperparams: [
      { key: 'Kelas', value: 'negative, neutral, positive' },
      { key: 'Max length', value: '128 token' },
      { key: 'Batch size', value: '32' },
      { key: 'Epochs', value: '3 (checkpoint val_loss terbaik)' },
      { key: 'Weight decay', value: '0.01 · grad clip 1.0' },
    ],
    pipelineSteps: [
      'Hapus baris kosong pada cleaned_review/sentiments, rapikan spasi, lalu hapus duplikat teks.',
      'Lakukan stratified split 70/15/15 agar proporsi negative/neutral/positive tetap seimbang.',
      'Augmentasi 25% data latih kelas minoritas (negative) menggunakan random adjacent word swap.',
      'Lakukan tokenisasi dengan tokenizer bert-base-uncased (padding, truncation, max_len=128).',
      'Fine-tune dengan inverse-frequency class weights dan analisis pasangan prediksi salah (True → Pred).',
    ],
    codeExcerpt: `class_counts = train_source["label_id"].value_counts().sort_index().to_numpy()
class_weights = (len(train_source) / (num_labels * class_counts)).astype(np.float32)
criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)`,
    webDeploymentNote:
      'Karena model penuh BERT (110M parameter) membutuhkan memori GPU yang terlalu besar untuk tab browser standar, dashboard ini melatih neural classifier TF-IDF / N-Gram TensorFlow.js langsung di browser pada teks.csv (mendukung upload CSV asli) dengan tetap menjaga seluruh tahapan preprocessing, augmentasi, dan evaluasi.',
  },
  {
    id: 'task3',
    taskLabel: 'Task 3',
    title: 'Tabular Classification',
    dataset: 'tabular.csv (Adult Income: income_>50K)',
    framework: 'PyTorch / TabNet → TF.js Residual MLP',
    backbone: 'TabNetClassifier / TabularTransferNet',
    split: '70% Train / 15% Val / 15% Test (stratified)',
    augmentation: 'Gaussian noise (σ=0.05) pada kolom numerik',
    lossAndOptimizer: 'Balanced CrossEntropyLoss · AdamW (1e-3)',
    hyperparams: [
      { key: 'Target', value: 'income_>50K (0: <=50K, 1: >50K)' },
      { key: 'Hidden dim', value: '192 (SiLU + BatchNorm + Skip)' },
      { key: 'Batch size', value: '256' },
      { key: 'Epochs', value: '20 (checkpoint val_loss terbaik)' },
      { key: 'Dropout', value: '0.25 · weight decay 1e-4' },
    ],
    pipelineSteps: [
      'Rapikan nama kolom dan ubah token "?" menjadi NaN agar proses imputasi akurat.',
      'Lakukan stratified split 70/15/15 sebelum fit scaler/encoder untuk mencegah data leakage.',
      'ColumnTransformer: Median + StandardScaler (numerik), Mode + OneHotEncoder (kategorikal).',
      'Gandakan data latih dengan menambahkan Gaussian noise (σ=0.05) khusus pada fitur numerik.',
      'Latih TabNetClassifier (atau fallback Residual MLP TabularTransferNet) dengan balanced class weights.',
    ],
    codeExcerpt: `class TabularTransferNet(nn.Module):
    def forward(self, x):
        h = self.input_layer(x)
        out = self.act(h + self.block(h))  # Residual skip connection
        return self.head(out)`,
    webDeploymentNote:
      'Diimplementasikan ulang langsung di TensorFlow.js dengan logika preprocessing, toggle augmentasi Gaussian noise, class weights, serta pilihan arsitektur Residual MLP / Compact MLP / Linear yang sama.',
  },
  {
    id: 'bonus',
    taskLabel: 'Bonus',
    title: 'Benchmark Multi-Model',
    dataset: 'Fisher Iris & UCI Wine (+ CSV Kustom)',
    framework: 'TensorFlow.js (in-browser WebGL/CPU)',
    backbone: 'Linear Softmax vs Deep MLP vs Residual ELUNet',
    split: '70% Train / 15% Val / 15% Test (stratified)',
    augmentation: 'Standardisasi fitur khusus dari train split',
    lossAndOptimizer: 'Categorical Crossentropy · Adam (0.02)',
    hyperparams: [
      { key: 'Model dibandingkan', value: '3 arsitektur sekaligus' },
      { key: 'Bukti visual', value: 'Canvas decision boundary 2D live' },
      { key: 'Dataset', value: 'Iris (90), Wine (60), CSV Kustom' },
      { key: 'Metrik', value: 'Acc, Macro F1, Loss, Params, ms' },
    ],
    pipelineSteps: [
      'Pilih dataset baru di luar Modul 5 (Iris atau Wine) atau unggah file CSV numerik Anda sendiri.',
      'Lakukan standardisasi fitur berdasarkan mean/std dari train split saja agar bebas data leakage.',
      'Latih 3 arsitektur TensorFlow.js berbeda secara berurutan pada split data yang identik.',
      'Bandingkan accuracy, Macro F1, jumlah parameter, dan kurva validasi dalam satu tabel leaderboard.',
      'Tampilkan decision boundary 2D secara live untuk pasangan sumbu fitur mana pun.',
    ],
    codeExcerpt: `// Sampling decision boundary 2D real-time di TF.js
const grid = tf.tensor2d(meshPoints);
const probs = model.predict(grid) as tf.Tensor;
const classes = await probs.argMax(1).data();`,
    webDeploymentNote:
      'Dirancang khusus untuk ekstensi nilai maksimal (100%): memperkenalkan dataset baru dan benchmarking multi-model langsung di dalam dashboard web TensorFlow.js.',
  },
];


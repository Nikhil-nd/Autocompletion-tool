# 🧠 Advanced ML Architecture - Vector Embeddings Implementation

## Overview

This autocompletion system uses state-of-the-art Machine Learning techniques including **Word2Vec-style embeddings**, **cosine similarity**, **semantic clustering**, and **neural network-inspired scoring**.

---

## 🎯 Core ML Algorithms Implemented

### 1. **Word2Vec with Skip-gram Architecture**

#### What is Word2Vec?
Word2Vec learns vector representations of words by analyzing their context. Words that appear in similar contexts get similar vector representations.

#### Skip-gram Model
- **Input**: Center word
- **Output**: Predict surrounding context words
- **Window Size**: 2 tokens before and after

#### Implementation Details:
```javascript
// Vector dimension: 50D
embeddingDim = 50

// Each token gets a 50-dimensional vector
embeddings: Map<token, float[50]>

// Training process:
1. Initialize random vectors (Xavier initialization)
2. Build co-occurrence matrix
3. For each center word:
   - Get context words in window
   - Compute similarity with context
   - Update vectors via gradient descent
4. Normalize vectors to unit length
```

#### Mathematical Foundation:
```
For center word w_c and context word w_o:
- Embedding: v_c ∈ ℝ^50
- Context vector: v_o ∈ ℝ^50
- Similarity: sim = cos(v_c, v_o)
- Loss: L = -log(σ(v_c · v_o))
- Update: v_c ← v_c + α·∇L
```

---

### 2. **Cosine Similarity for Semantic Matching**

#### Formula:
```
similarity(A, B) = (A · B) / (||A|| × ||B||)

Where:
- A · B = dot product
- ||A|| = Euclidean norm of vector A
- Result ∈ [-1, 1]
```

#### Implementation:
```javascript
cosineSimilarity(vec1, vec2) {
    dotProduct = Σ(vec1[i] × vec2[i])
    norm1 = √(Σ(vec1[i]²))
    norm2 = √(Σ(vec2[i]²))
    return dotProduct / (norm1 × norm2)
}
```

#### Usage:
- Find semantically similar tokens
- Compare context vectors with candidate words
- Boost suggestions based on semantic relevance

---

### 3. **TF-IDF (Term Frequency-Inverse Document Frequency)**

#### Formula:
```
TF-IDF(t, d, D) = TF(t, d) × IDF(t, D)

Where:
TF(t, d) = count(t, d) / |d|
IDF(t, D) = log(|D| / DF(t))

t = token
d = current document
D = all documents
DF(t) = number of documents containing t
```

#### Purpose:
- Identify important tokens vs common noise
- Balance frequency with uniqueness
- Improve ranking of rare but relevant suggestions

---

### 4. **Semantic Clustering (K-means on Embeddings)**

#### Algorithm:
```
1. Initialize K random centroids from embeddings
2. For each iteration:
   a. Assign each token to nearest centroid (Euclidean distance)
   b. Recompute centroids as mean of cluster members
3. Repeat until convergence (10 iterations)
```

#### Benefits:
- Group semantically related tokens
- Enable "if you like X, try Y" suggestions
- Improve context understanding

#### Example Clusters:
```
Cluster 1: [function, method, async, await, return]
Cluster 2: [const, let, var, variable, declare]
Cluster 3: [class, constructor, extends, super, this]
```

---

### 5. **Multi-Strategy Neural Scoring**

#### Scoring Function Components:

```javascript
Total Score = 
    TF-IDF Score          × 20%  +
    Vector Similarity     × 30%  +
    N-gram Probability    × 25%  +
    Semantic Cluster      × 10%  +
    Length Optimization   × 10%  +
    Prefix Match          × 5%
```

#### Detailed Breakdown:

**A. TF-IDF Score (20%)**
```
score += computeTFIDF(token, freq, total) × 0.20
```

**B. Vector Embedding Similarity (30%)**
```
contextVec = average(embeddings[context_tokens])
tokenVec = embeddings[token]
similarity = cosine(contextVec, tokenVec)
score += max(0, similarity) × 0.30
```

**C. N-gram Probability (25%)**
```
P(token | context) = count(context, token) / count(context)
score += P(token | context) × 0.25
```

**D. Semantic Cluster Bonus (10%)**
```
if inSameCluster(lastToken, token):
    score += 0.10
```

**E. Length Optimization (10%)**
```
penalty = max(0, 1 - length/20)
score += penalty × 0.10
```

**F. Prefix Match Bonus (5%)**
```
if token.startsWith(prefix):
    ratio = prefixLength / tokenLength
    score += ratio × 0.05
```

---

## 📊 Data Structures

### 1. Vocabulary & Mappings
```javascript
vocabulary: Set<string>                  // All unique tokens
tokenToId: Map<string, number>          // Token → ID
idToToken: Map<number, string>          // ID → Token
tokenFrequency: Map<string, number>     // Frequency counts
```

### 2. Embeddings
```javascript
embeddings: Map<string, float[]>        // Token → 50D vector
contextVectors: Map<string, float[]>    // Context → aggregated vector
```

### 3. Co-occurrence Matrix
```javascript
cooccurrenceMatrix: Map<string, Map<string, number>>
// centerToken → (contextToken → weight)
```

### 4. N-gram Models
```javascript
bigramModel: Map<string, Map<string, number>>   // P(w2 | w1)
trigramModel: Map<string, Map<string, number>>  // P(w3 | w1, w2)
ngramModel: Map<string, Map<string, number>>    // Higher-order
```

### 5. TF-IDF Data
```javascript
documentFrequency: Map<string, number>  // DF(token)
totalDocuments: number                   // |D|
```

### 6. Semantic Clusters
```javascript
semanticClusters: Map<number, string[]>
// clusterId → [token1, token2, ...]
```

---

## 🔄 Training Pipeline

### Stage 1: Tokenization
```
Input Text → Regex Split → Token Array
"function hello() {" → ["function", "hello", "(", ")", "{"]
```

### Stage 2: Vocabulary Building
```
For each token:
1. Add to vocabulary Set
2. Assign unique ID
3. Increment frequency counter
4. Update document frequency for TF-IDF
```

### Stage 3: Embedding Training (Skip-gram)
```
For each epoch (3 iterations):
    For each center token:
        Get context window (±2 tokens)
        For each context token:
            Compute similarity
            Calculate gradient
            Update embeddings via SGD
        Normalize vector to unit length
```

### Stage 4: N-gram Model Building
```
For n in [2, 3, ..., contextWindow]:
    For each sequence of n+1 tokens:
        Extract context (first n tokens)
        Extract target (n+1 token)
        Increment count(context → target)
```

### Stage 5: Semantic Clustering
```
K-means on embeddings:
1. Initialize K random centroids
2. Assign tokens to nearest centroid
3. Recompute centroids
4. Repeat until stable
```

---

## 🎯 Prediction Pipeline

### Step 1: Context Extraction
```javascript
input: "const myFunc = async () =>"
tokens: ["const", "myFunc", "=", "async", "(", ")", "=>"]
context: ["async", "(", ")", "=>"]  // Last 3 tokens
prefix: "=>"  // Current partial token
```

### Step 2: Multi-Strategy Suggestion Generation

**Strategy 0: Vector Similarity** ⭐ NEW!
```
lastToken = "=>"
similar = findSimilarTokens(lastToken, 15)
// Uses cosine similarity on embeddings
// Returns tokens with high semantic similarity
```

**Strategy 1: Trigram Model**
```
trigram = "() =>"
candidates = trigramModel[trigram]
// Most specific context
```

**Strategy 2: Bigram Model**
```
bigram = "=>"
candidates = bigramModel[bigram]
```

**Strategy 3: Prefix Matching**
```
candidates = vocabulary.filter(t => t.startsWith(prefix))
```

**Strategy 4: N-gram Context**
```
For n in [2, 3]:
    ngram = context[-n:]
    candidates += ngramModel[ngram]
```

**Strategy 5: Semantic Clusters** ⭐ NEW!
```
cluster = findCluster(lastToken)
candidates += cluster.members
// Suggest semantically related tokens
```

### Step 3: Scoring & Ranking
```
For each candidate:
1. Compute multi-component score
2. Apply strategy-specific weight
3. Aggregate scores from all strategies
4. Sort by final score descending
5. Return top K suggestions
```

---

## 🧮 Mathematical Optimizations

### 1. Vector Normalization
```
Normalize after training to ensure:
||v|| = 1 for all embeddings
```
Benefits: Faster cosine similarity (just dot product)

### 2. Xavier Initialization
```
scale = √(2 / embeddingDim)
initial_value = random(-scale, scale)
```
Benefits: Prevents vanishing/exploding gradients

### 3. Learning Rate Decay
```
lr(epoch) = initial_lr × (1 - epoch/max_epochs)
```
Benefits: Stable convergence

### 4. Mean Pooling for Context
```
contextVec = (1/n) × Σ(embeddings[tokens])
```
Benefits: Aggregate multiple context tokens

---

## 📈 Performance Characteristics

### Time Complexity:

**Training:**
- Tokenization: O(n) where n = text length
- Embedding training: O(e × n × w × d) 
  - e = epochs (3)
  - n = tokens
  - w = window (2)
  - d = embedding dim (50)
- N-gram building: O(n × c) where c = context window
- K-means clustering: O(k × i × v × d)
  - k = clusters (10)
  - i = iterations (10)
  - v = vocabulary size
  - d = embedding dim

**Prediction:**
- Context extraction: O(1)
- Vector similarity: O(k × d) where k = top-k
- N-gram lookup: O(1) average (hash map)
- Scoring: O(m × d) where m = candidates
- Total: O(v) worst case, O(log v) average

### Space Complexity:
- Embeddings: O(v × d) ≈ v × 50 floats
- N-grams: O(n²) for bigrams, O(n³) for trigrams
- Co-occurrence: O(v²) worst case
- Clusters: O(v)
- Total: O(v² + v×d)

---

## 🎓 Key ML Concepts Applied

### 1. **Distributed Representation**
Each word is represented as a dense vector in continuous space rather than one-hot encoding.

### 2. **Distributional Semantics**
"Words that occur in similar contexts tend to have similar meanings"

### 3. **Dimensionality Reduction**
50D embeddings capture semantic relationships in compact form

### 4. **Transfer Learning**
Pre-trained on programming keywords, fine-tuned on user code

### 5. **Ensemble Methods**
Multiple strategies combined with weighted voting

### 6. **Unsupervised Learning**
No labeled data needed - learns from raw text patterns

---

## 🔬 Advanced Features

### 1. **Similarity Exploration**
```javascript
model.exploreSimilarity("function", 5)
// Output:
// 1. async (0.8234)
// 2. method (0.7891)
// 3. constructor (0.7456)
```

### 2. **Cluster Analysis**
```javascript
model.getClusterMembers("const")
// Output: { clusterId: 2, tokens: ["let", "var", "variable"] }
```

### 3. **Context-Aware Ranking**
Suggestions dynamically adapt based on:
- Recent typing patterns
- Semantic similarity to context
- Statistical likelihood
- Code structure patterns

---

## 🚀 Future Enhancements

1. **Attention Mechanisms**: Weight context tokens differently
2. **Transformer Architecture**: Multi-head self-attention
3. **BERT-style Pre-training**: Bidirectional context
4. **Graph Neural Networks**: Capture code syntax trees
5. **Reinforcement Learning**: User feedback for ranking

---

## 📚 References

- Mikolov et al. (2013): "Efficient Estimation of Word Representations in Vector Space"
- Pennington et al. (2014): "GloVe: Global Vectors for Word Representation"
- Bojanowski et al. (2017): "Enriching Word Vectors with Subword Information"
- Vaswani et al. (2017): "Attention Is All You Need"

---

## 💡 Key Takeaways

This implementation demonstrates:
✅ Word2Vec Skip-gram embeddings  
✅ Cosine similarity for semantic matching  
✅ TF-IDF for relevance scoring  
✅ K-means clustering for grouping  
✅ Multi-strategy ensemble predictions  
✅ Neural-inspired scoring functions  
✅ Context-aware autocompletion  

All running **entirely in the browser** with **no backend required**! 🎉

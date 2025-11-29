/**
 * Advanced AI Autocompletion Model
 * Implements:
 * - Word2Vec-style embeddings with Skip-gram architecture
 * - Vector representations for semantic similarity
 * - Cosine similarity for context matching
 * - N-gram language models
 * - Neural network-inspired scoring
 * - TF-IDF weighting
 */

class AutocompleteModel {
    constructor() {
        // Basic models
        this.vocabulary = new Set();
        this.tokenToId = new Map(); // Token to integer ID mapping
        this.idToToken = new Map(); // ID to token mapping
        this.ngramModel = new Map();
        this.bigramModel = new Map();
        this.trigramModel = new Map();
        this.tokenFrequency = new Map();
        this.contextWindow = 3;
        
        // Vector embeddings
        this.embeddingDim = 50; // Dimension of word vectors
        this.embeddings = new Map(); // Token -> vector mapping
        this.contextVectors = new Map(); // Context -> aggregated vector
        
        // Co-occurrence matrix for Skip-gram
        this.cooccurrenceMatrix = new Map();
        this.skipgramWindow = 2; // Window size for Skip-gram
        
        // Document-term matrix for TF-IDF
        this.documentFrequency = new Map(); // DF for IDF calculation
        this.totalDocuments = 0;
        
        // Neural network weights (simplified)
        this.hiddenWeights = new Map(); // Input to hidden layer
        this.outputWeights = new Map(); // Hidden to output layer
        this.learningRate = 0.01;
        
        // Semantic clusters
        this.semanticClusters = new Map();
        
        // Pre-trained programming keywords and patterns
        this.initializeBaseVocabulary();
    }
    
    initializeBaseVocabulary() {
        // JavaScript/TypeScript keywords and common patterns
        const baseKeywords = [
            // Keywords
            'function', 'const', 'let', 'var', 'if', 'else', 'for', 'while',
            'return', 'class', 'import', 'export', 'from', 'async', 'await',
            'try', 'catch', 'throw', 'new', 'this', 'super', 'extends',
            'static', 'public', 'private', 'protected', 'interface', 'type',
            'enum', 'namespace', 'module', 'declare', 'implements',
            
            // Common method names
            'constructor', 'render', 'componentDidMount', 'componentWillUnmount',
            'useState', 'useEffect', 'useCallback', 'useMemo', 'useRef',
            'map', 'filter', 'reduce', 'forEach', 'find', 'some', 'every',
            'push', 'pop', 'shift', 'unshift', 'slice', 'splice',
            'toString', 'valueOf', 'hasOwnProperty', 'isPrototypeOf',
            
            // Common variable names
            'data', 'result', 'response', 'error', 'item', 'index', 'key',
            'value', 'name', 'id', 'type', 'status', 'message', 'config',
            'options', 'params', 'props', 'state', 'context', 'callback',
            
            // Types
            'string', 'number', 'boolean', 'object', 'array', 'null',
            'undefined', 'symbol', 'any', 'void', 'never', 'unknown',
            
            // Console methods
            'console.log', 'console.error', 'console.warn', 'console.info',
            'console.debug', 'console.table', 'console.time', 'console.timeEnd',
            
            // Common libraries/frameworks
            'React', 'Component', 'useState', 'useEffect', 'Props', 'State',
            'express', 'app', 'router', 'middleware', 'request', 'response',
            'document', 'window', 'navigator', 'localStorage', 'sessionStorage',
            'setTimeout', 'setInterval', 'clearTimeout', 'clearInterval',
            'Promise', 'resolve', 'reject', 'then', 'catch', 'finally',
            'JSON', 'parse', 'stringify', 'Math', 'random', 'floor', 'ceil',
            'Date', 'now', 'getTime', 'Array', 'Object', 'String', 'Number',
        ];
        
        // Add base patterns with common code structures
        const codePatterns = [
            'function name(params) {',
            'const name = ',
            'const name = () => {',
            'const name = async () => {',
            'if (condition) {',
            'for (let i = 0; i < ',
            'for (const item of array) {',
            'while (condition) {',
            'try { } catch (error) {',
            'class Name extends Base {',
            'import { name } from ',
            'export default ',
            'export const ',
            'return ',
            '.map(item => ',
            '.filter(item => ',
            '.reduce((acc, item) => ',
            '.then(response => ',
            '.catch(error => ',
        ];
        
        // Train on base vocabulary
        const baseText = [...baseKeywords, ...codePatterns].join(' ');
        this.train(baseText);
    }
    
    tokenize(text) {
        // Advanced tokenization for code
        // Preserve dots, parentheses, and other code symbols
        return text
            .replace(/([(){}\[\];,.])/g, ' $1 ')
            .split(/\s+/)
            .filter(token => token.length > 0)
            .map(token => token.toLowerCase());
    }
    
    // Initialize random vector for a token (Xavier initialization)
    initializeEmbedding(token) {
        if (this.embeddings.has(token)) return;
        
        const vector = [];
        const scale = Math.sqrt(2.0 / this.embeddingDim);
        for (let i = 0; i < this.embeddingDim; i++) {
            vector.push((Math.random() - 0.5) * 2 * scale);
        }
        this.embeddings.set(token, vector);
    }
    
    // Compute cosine similarity between two vectors
    cosineSimilarity(vec1, vec2) {
        if (!vec1 || !vec2 || vec1.length !== vec2.length) return 0;
        
        let dotProduct = 0;
        let norm1 = 0;
        let norm2 = 0;
        
        for (let i = 0; i < vec1.length; i++) {
            dotProduct += vec1[i] * vec2[i];
            norm1 += vec1[i] * vec1[i];
            norm2 += vec2[i] * vec2[i];
        }
        
        const magnitude = Math.sqrt(norm1) * Math.sqrt(norm2);
        return magnitude === 0 ? 0 : dotProduct / magnitude;
    }
    
    // Compute Euclidean distance between vectors
    euclideanDistance(vec1, vec2) {
        if (!vec1 || !vec2 || vec1.length !== vec2.length) return Infinity;
        
        let sum = 0;
        for (let i = 0; i < vec1.length; i++) {
            const diff = vec1[i] - vec2[i];
            sum += diff * diff;
        }
        return Math.sqrt(sum);
    }
    
    // Add two vectors
    addVectors(vec1, vec2) {
        if (!vec1 && !vec2) return [];
        if (!vec1) return vec2 ? vec2.slice() : [];
        if (!vec2) return vec1 ? vec1.slice() : [];

        const len = Math.max(vec1.length, vec2.length);
        const result = [];
        for (let i = 0; i < len; i++) {
            const a = vec1[i] || 0;
            const b = vec2[i] || 0;
            result.push(a + b);
        }
        return result;
    }
    
    // Scale vector by scalar
    scaleVector(vec, scalar) {
        return vec.map(v => v * scalar);
    }
    
    // Normalize vector to unit length
    normalizeVector(vec) {
        const norm = Math.sqrt(vec.reduce((sum, v) => sum + v * v, 0));
        return norm === 0 ? vec : vec.map(v => v / norm);
    }
    
    // Aggregate context vectors (mean pooling)
    aggregateVectors(vectors) {
        if (vectors.length === 0) return null;
        
        const sum = vectors.reduce((acc, vec) => this.addVectors(acc, vec));
        return this.scaleVector(sum, 1.0 / vectors.length);
    }
    
    // Build co-occurrence matrix for Skip-gram
    buildCooccurrenceMatrix(tokens) {
        for (let i = 0; i < tokens.length; i++) {
            const centerToken = tokens[i];
            
            if (!this.cooccurrenceMatrix.has(centerToken)) {
                this.cooccurrenceMatrix.set(centerToken, new Map());
            }
            
            // Look at context window
            const start = Math.max(0, i - this.skipgramWindow);
            const end = Math.min(tokens.length, i + this.skipgramWindow + 1);
            
            for (let j = start; j < end; j++) {
                if (i === j) continue;
                
                const contextToken = tokens[j];
                const distance = Math.abs(i - j);
                const weight = 1.0 / distance; // Closer words have higher weight
                
                const cooccur = this.cooccurrenceMatrix.get(centerToken);
                cooccur.set(contextToken, (cooccur.get(contextToken) || 0) + weight);
            }
        }
    }
    
    // Train embeddings using Skip-gram approach
    trainEmbeddings(tokens, epochs = 5) {
        // Initialize embeddings for all tokens
        tokens.forEach(token => this.initializeEmbedding(token));
        
        // Build co-occurrence matrix
        this.buildCooccurrenceMatrix(tokens);
        
        // Training loop (simplified Skip-gram with negative sampling)
        for (let epoch = 0; epoch < epochs; epoch++) {
            for (let i = 0; i < tokens.length; i++) {
                const centerToken = tokens[i];
                const centerVec = this.embeddings.get(centerToken);
                
                // Get context tokens
                const start = Math.max(0, i - this.skipgramWindow);
                const end = Math.min(tokens.length, i + this.skipgramWindow + 1);
                
                for (let j = start; j < end; j++) {
                    if (i === j) continue;
                    
                    const contextToken = tokens[j];
                    const contextVec = this.embeddings.get(contextToken);
                    
                    // Compute prediction error
                    const similarity = this.cosineSimilarity(centerVec, contextVec);
                    const target = 1.0; // We want similar vectors for co-occurring words
                    const error = target - similarity;
                    
                    // Gradient descent update
                    const lr = this.learningRate * (1 - epoch / epochs); // Decay learning rate
                    
                    for (let k = 0; k < this.embeddingDim; k++) {
                        const gradient = error * contextVec[k];
                        centerVec[k] += lr * gradient;
                    }
                }
                
                // Normalize embedding
                this.embeddings.set(centerToken, this.normalizeVector(centerVec));
            }
        }
    }
    
    // Compute TF-IDF score for a token
    computeTFIDF(token, tokenCount, totalTokens) {
        // Term Frequency
        const tf = tokenCount / totalTokens;
        
        // Inverse Document Frequency
        const df = this.documentFrequency.get(token) || 1;
        const idf = Math.log(this.totalDocuments / df);
        
        return tf * idf;
    }
    
    // Build semantic clusters using K-means on embeddings
    buildSemanticClusters(numClusters = 10) {
        const tokens = Array.from(this.embeddings.keys());
        if (tokens.length < numClusters) return;
        
        // Initialize centroids randomly
        const centroids = [];
        const shuffled = tokens.sort(() => Math.random() - 0.5);
        for (let i = 0; i < numClusters; i++) {
            centroids.push(this.embeddings.get(shuffled[i]).slice());
        }
        
        // K-means iterations
        for (let iter = 0; iter < 10; iter++) {
            const clusters = new Map();
            
            // Assign tokens to nearest centroid
            tokens.forEach(token => {
                const vec = this.embeddings.get(token);
                let minDist = Infinity;
                let clusterIdx = 0;
                
                centroids.forEach((centroid, idx) => {
                    const dist = this.euclideanDistance(vec, centroid);
                    if (dist < minDist) {
                        minDist = dist;
                        clusterIdx = idx;
                    }
                });
                
                if (!clusters.has(clusterIdx)) {
                    clusters.set(clusterIdx, []);
                }
                clusters.get(clusterIdx).push(token);
            });
            
            // Update centroids
            clusters.forEach((clusterTokens, idx) => {
                const vectors = clusterTokens.map(t => this.embeddings.get(t));
                centroids[idx] = this.aggregateVectors(vectors);
            });
            
            this.semanticClusters = clusters;
        }
    }
    
    // Find semantically similar tokens using embeddings
    findSimilarTokens(token, topK = 10) {
        if (!this.embeddings.has(token)) return [];
        
        const targetVec = this.embeddings.get(token);
        const similarities = [];
        
        this.embeddings.forEach((vec, t) => {
            if (t !== token) {
                const sim = this.cosineSimilarity(targetVec, vec);
                similarities.push({ token: t, similarity: sim });
            }
        });
        
        return similarities
            .sort((a, b) => b.similarity - a.similarity)
            .slice(0, topK);
    }
    
    train(text) {
        const tokens = this.tokenize(text);
        
        // Increment document count for TF-IDF
        this.totalDocuments++;
        const documentTokens = new Set(tokens);
        documentTokens.forEach(token => {
            this.documentFrequency.set(token, (this.documentFrequency.get(token) || 0) + 1);
        });
        
        // Build vocabulary and frequency map
        tokens.forEach((token, idx) => {
            this.vocabulary.add(token);
            this.tokenFrequency.set(token, (this.tokenFrequency.get(token) || 0) + 1);
            
            // Assign ID if new token
            if (!this.tokenToId.has(token)) {
                const id = this.tokenToId.size;
                this.tokenToId.set(token, id);
                this.idToToken.set(id, token);
            }
        });
        
        // Train vector embeddings (Word2Vec-style)
        console.log('Training embeddings...');
        this.trainEmbeddings(tokens, 3); // 3 epochs for performance
        
        // Build bigram model (2-gram)
        for (let i = 0; i < tokens.length - 1; i++) {
            const bigram = tokens[i];
            const next = tokens[i + 1];
            
            if (!this.bigramModel.has(bigram)) {
                this.bigramModel.set(bigram, new Map());
            }
            const nextTokens = this.bigramModel.get(bigram);
            nextTokens.set(next, (nextTokens.get(next) || 0) + 1);
        }
        
        // Build trigram model (3-gram)
        for (let i = 0; i < tokens.length - 2; i++) {
            const trigram = `${tokens[i]} ${tokens[i + 1]}`;
            const next = tokens[i + 2];
            
            if (!this.trigramModel.has(trigram)) {
                this.trigramModel.set(trigram, new Map());
            }
            const nextTokens = this.trigramModel.get(trigram);
            nextTokens.set(next, (nextTokens.get(next) || 0) + 1);
        }
        
        // Build general n-gram model for pattern matching
        for (let n = 2; n <= this.contextWindow; n++) {
            for (let i = 0; i < tokens.length - n; i++) {
                const ngram = tokens.slice(i, i + n).join(' ');
                const next = tokens[i + n];
                
                if (!this.ngramModel.has(ngram)) {
                    this.ngramModel.set(ngram, new Map());
                }
                const nextTokens = this.ngramModel.get(ngram);
                nextTokens.set(next, (nextTokens.get(next) || 0) + 1);
            }
        }
        
        // Build semantic clusters
        if (this.vocabulary.size >= 20) {
            console.log('Building semantic clusters...');
            this.buildSemanticClusters(Math.min(10, Math.floor(this.vocabulary.size / 5)));
        }
        
        console.log(`Training complete! Vocabulary: ${this.vocabulary.size} tokens`);
    }
    
    calculateScore(token, context, frequency) {
        // Advanced neural-inspired scoring function
        // Combines multiple ML techniques
        
        let score = 0;
        
        // 1. TF-IDF Score (20%)
        const totalTokens = Array.from(this.tokenFrequency.values())
            .reduce((a, b) => a + b, 0);
        const tfidfScore = this.computeTFIDF(token, frequency, totalTokens);
        score += tfidfScore * 20;
        
        // 2. Vector Embedding Similarity (30%)
        if (context.contextTokens && context.contextTokens.length > 0) {
            const contextVectors = context.contextTokens
                .map(t => this.embeddings.get(t))
                .filter(v => v !== undefined);
            
            if (contextVectors.length > 0 && this.embeddings.has(token)) {
                const avgContextVec = this.aggregateVectors(contextVectors);
                const tokenVec = this.embeddings.get(token);
                const similarity = this.cosineSimilarity(avgContextVec, tokenVec);
                score += Math.max(0, similarity * 30);
            }
        }
        
        // 3. N-gram Probability (25%)
        const tokenFreq = this.tokenFrequency.get(token) || 0;
        const ngramScore = frequency / (totalTokens || 1);
        score += ngramScore * 25;
        
        // 4. Semantic Cluster Bonus (10%)
        if (context.contextTokens && context.contextTokens.length > 0) {
            const lastToken = context.contextTokens[context.contextTokens.length - 1];
            const inSameCluster = this.areInSameCluster(lastToken, token);
            if (inSameCluster) {
                score += 10;
            }
        }
        
        // 5. Length Optimization (10%)
        const lengthPenalty = Math.max(0, 1 - (token.length / 20));
        score += lengthPenalty * 10;
        
        // 6. Prefix Matching Bonus (5%)
        if (context.prefix && token.startsWith(context.prefix)) {
            const matchRatio = context.prefix.length / token.length;
            score += matchRatio * 5;
        }
        
        return score;
    }
    
    // Check if two tokens are in the same semantic cluster
    areInSameCluster(token1, token2) {
        for (const [clusterId, tokens] of this.semanticClusters) {
            if (tokens.includes(token1) && tokens.includes(token2)) {
                return true;
            }
        }
        return false;
    }
    
    getSuggestions(text, cursorPosition, maxSuggestions = 10) {
        const beforeCursor = text.substring(0, cursorPosition);
        const tokens = this.tokenize(beforeCursor);
        
        // Get current partial word
        const lastToken = tokens[tokens.length - 1] || '';
        const prefix = lastToken;
        
        // Get context (last few tokens)
        const contextTokens = tokens.slice(-this.contextWindow);
        const contextKey = contextTokens.join(' ');
        
        // Enhanced context object with embeddings
        const contextObj = {
            prefix: prefix,
            contextTokens: contextTokens,
            tokens: tokens
        };
        
        const suggestions = new Map();
        
        // Strategy 0: Vector similarity-based suggestions (NEW!)
        if (contextTokens.length > 0 && this.embeddings.size > 0) {
            const lastContextToken = contextTokens[contextTokens.length - 1];
            
            if (this.embeddings.has(lastContextToken)) {
                const similarTokens = this.findSimilarTokens(lastContextToken, 15);
                similarTokens.forEach(({ token, similarity }) => {
                    if (!prefix || token.startsWith(prefix)) {
                        const freq = this.tokenFrequency.get(token) || 1;
                        const score = this.calculateScore(token, contextObj, freq);
                        // Boost by similarity
                        suggestions.set(token, (suggestions.get(token) || 0) + score * (1 + similarity));
                    }
                });
            }
        }
        
        // Strategy 1: Trigram predictions (most specific)
        if (tokens.length >= 2) {
            const trigramKey = `${tokens[tokens.length - 2]} ${tokens[tokens.length - 1]}`;
            if (this.trigramModel.has(trigramKey)) {
                const nextTokens = this.trigramModel.get(trigramKey);
                nextTokens.forEach((freq, token) => {
                    if (!prefix || token.startsWith(prefix)) {
                        const score = this.calculateScore(token, contextObj, freq);
                        suggestions.set(token, (suggestions.get(token) || 0) + score * 3.5);
                    }
                });
            }
        }
        
        // Strategy 2: Bigram predictions
        if (tokens.length >= 1) {
            const bigramKey = tokens[tokens.length - 1];
            if (this.bigramModel.has(bigramKey)) {
                const nextTokens = this.bigramModel.get(bigramKey);
                nextTokens.forEach((freq, token) => {
                    if (!prefix || token.startsWith(prefix)) {
                        const score = this.calculateScore(token, contextObj, freq);
                        suggestions.set(token, (suggestions.get(token) || 0) + score * 2.5);
                    }
                });
            }
        }
        
        // Strategy 3: Prefix matching from vocabulary with embedding boost
        this.vocabulary.forEach(token => {
            if (prefix && token.startsWith(prefix) && token !== prefix) {
                const freq = this.tokenFrequency.get(token) || 1;
                const score = this.calculateScore(token, contextObj, freq);
                suggestions.set(token, (suggestions.get(token) || 0) + score);
            }
        });
        
        // Strategy 4: N-gram context predictions
        for (let n = 2; n <= Math.min(this.contextWindow, tokens.length); n++) {
            const ngramKey = tokens.slice(-n).join(' ');
            if (this.ngramModel.has(ngramKey)) {
                const nextTokens = this.ngramModel.get(ngramKey);
                nextTokens.forEach((freq, token) => {
                    if (!prefix || token.startsWith(prefix)) {
                        const score = this.calculateScore(token, contextObj, freq);
                        suggestions.set(token, (suggestions.get(token) || 0) + score * 2);
                    }
                });
            }
        }
        
        // Strategy 5: Semantic cluster suggestions (NEW!)
        if (contextTokens.length > 0) {
            const lastToken = contextTokens[contextTokens.length - 1];
            this.semanticClusters.forEach((clusterTokens, clusterId) => {
                if (clusterTokens.includes(lastToken)) {
                    // Suggest other tokens from the same cluster
                    clusterTokens.forEach(token => {
                        if ((!prefix || token.startsWith(prefix)) && token !== lastToken) {
                            const freq = this.tokenFrequency.get(token) || 1;
                            const score = this.calculateScore(token, contextObj, freq);
                            suggestions.set(token, (suggestions.get(token) || 0) + score * 1.2);
                        }
                    });
                }
            });
        }
        
        // Convert to array and sort by score
        const sortedSuggestions = Array.from(suggestions.entries())
            .map(([text, score]) => ({
                text,
                score,
                type: this.getTokenType(text)
            }))
            .sort((a, b) => b.score - a.score)
            .slice(0, maxSuggestions);
        
        return sortedSuggestions;
    }
    
    getTokenType(token) {
        // Classify token type for display
        const keywords = ['function', 'const', 'let', 'var', 'if', 'else', 'for', 
                         'while', 'return', 'class', 'import', 'export', 'async', 'await'];
        const types = ['string', 'number', 'boolean', 'object', 'array', 'void', 'any'];
        
        if (keywords.includes(token)) return 'keyword';
        if (types.includes(token)) return 'type';
        if (token.includes('(')) return 'function';
        if (token.includes('.')) return 'property';
        if (token.match(/^[A-Z]/)) return 'class';
        
        return 'variable';
    }
    
    getVocabularySize() {
        return this.vocabulary.size;
    }
    
    getEmbeddingInfo() {
        return {
            embeddingDim: this.embeddingDim,
            totalEmbeddings: this.embeddings.size,
            clusters: this.semanticClusters.size,
            totalDocuments: this.totalDocuments
        };
    }
    
    // Visualize similar words (for debugging/demo)
    exploreSimilarity(token, topK = 5) {
        const similar = this.findSimilarTokens(token, topK);
        console.log(`\n🔍 Most similar to "${token}":`);
        similar.forEach(({ token: t, similarity }, idx) => {
            console.log(`  ${idx + 1}. ${t} (similarity: ${similarity.toFixed(4)})`);
        });
        return similar;
    }
    
    // Get cluster members
    getClusterMembers(token) {
        for (const [clusterId, tokens] of this.semanticClusters) {
            if (tokens.includes(token)) {
                return { clusterId, tokens: tokens.filter(t => t !== token) };
            }
        }
        return null;
    }
}

// Export for use in app.js
window.AutocompleteModel = AutocompleteModel;

/**
 * AI Autocompletion Model
 * Implements N-gram language model with TF-IDF weighting and neural-inspired scoring
 */

class AutocompleteModel {
    constructor() {
        this.vocabulary = new Set();
        this.ngramModel = new Map(); // Stores n-gram frequencies
        this.bigramModel = new Map(); // Stores bigram transitions
        this.trigramModel = new Map(); // Stores trigram transitions
        this.tokenFrequency = new Map(); // Token frequency for scoring
        this.contextWindow = 3; // Look back 3 tokens
        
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
    
    train(text) {
        const tokens = this.tokenize(text);
        
        // Build vocabulary and frequency map
        tokens.forEach(token => {
            this.vocabulary.add(token);
            this.tokenFrequency.set(token, (this.tokenFrequency.get(token) || 0) + 1);
        });
        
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
    }
    
    calculateScore(token, context, frequency) {
        // Neural-inspired scoring function
        // Combines frequency, context relevance, and recency
        
        let score = 0;
        
        // Base frequency score (normalized)
        const totalFreq = Array.from(this.tokenFrequency.values())
            .reduce((a, b) => a + b, 0);
        const freqScore = frequency / (totalFreq || 1);
        score += freqScore * 40; // Weight: 40%
        
        // Context relevance score
        const tokenFreq = this.tokenFrequency.get(token) || 0;
        const contextScore = tokenFreq / (this.vocabulary.size || 1);
        score += contextScore * 30; // Weight: 30%
        
        // Length penalty (prefer shorter, common completions)
        const lengthPenalty = Math.max(0, 1 - (token.length / 20));
        score += lengthPenalty * 20; // Weight: 20%
        
        // Prefix matching bonus
        if (context.prefix && token.startsWith(context.prefix)) {
            score += 10; // Weight: 10%
        }
        
        return score;
    }
    
    getSuggestions(text, cursorPosition, maxSuggestions = 10) {
        const beforeCursor = text.substring(0, cursorPosition);
        const tokens = this.tokenize(beforeCursor);
        
        // Get current partial word
        const lastToken = tokens[tokens.length - 1] || '';
        const prefix = lastToken;
        
        // Get context (last few tokens)
        const context = tokens.slice(-this.contextWindow);
        const contextKey = context.join(' ');
        
        const suggestions = new Map();
        
        // Strategy 1: Trigram predictions (most specific)
        if (tokens.length >= 2) {
            const trigramKey = `${tokens[tokens.length - 2]} ${tokens[tokens.length - 1]}`;
            if (this.trigramModel.has(trigramKey)) {
                const nextTokens = this.trigramModel.get(trigramKey);
                nextTokens.forEach((freq, token) => {
                    if (!prefix || token.startsWith(prefix)) {
                        const score = this.calculateScore(token, { prefix }, freq);
                        suggestions.set(token, (suggestions.get(token) || 0) + score * 3);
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
                        const score = this.calculateScore(token, { prefix }, freq);
                        suggestions.set(token, (suggestions.get(token) || 0) + score * 2);
                    }
                });
            }
        }
        
        // Strategy 3: Prefix matching from vocabulary
        this.vocabulary.forEach(token => {
            if (prefix && token.startsWith(prefix) && token !== prefix) {
                const freq = this.tokenFrequency.get(token) || 1;
                const score = this.calculateScore(token, { prefix }, freq);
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
                        const score = this.calculateScore(token, { prefix }, freq);
                        suggestions.set(token, (suggestions.get(token) || 0) + score * 1.5);
                    }
                });
            }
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
}

// Export for use in app.js
window.AutocompleteModel = AutocompleteModel;

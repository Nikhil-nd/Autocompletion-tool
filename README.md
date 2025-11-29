# 🤖 AI-Powered Autocompletion Editor

A web-based code editor with intelligent autocompletion powered by Machine Learning algorithms, similar to VS Code's IntelliSense.

## 🎯 Features

- **Real-time AI Suggestions**: Get intelligent code completion as you type
- **Multiple ML Algorithms**: 
  - N-gram Language Model (Bigrams & Trigrams)
  - TF-IDF Weighting for relevance scoring
  - Context-aware predictions using sliding window
  - Neural-inspired scoring function
- **Custom Training**: Train the model on your own code samples
- **VS Code-like Interface**: Familiar keyboard shortcuts and UI
- **Pre-trained Vocabulary**: Comes with JavaScript/TypeScript keywords and patterns

## 🚀 Quick Start

1. **Open the project**: Simply open `index.html` in a modern web browser (Chrome, Firefox, Edge, Safari)

2. **Start coding**: Type in the editor and watch AI suggestions appear automatically

3. **Use keyboard shortcuts**:
   - `Tab` or `Enter` - Accept current suggestion
   - `↓` / `↑` - Navigate through suggestions
   - `Esc` - Close suggestions
   - `Ctrl+Space` - Manually trigger suggestions

## 🧠 Machine Learning Algorithms

### 1. **N-gram Language Model**
- **Bigram Model**: Predicts next token based on previous token
- **Trigram Model**: Predicts next token based on last 2 tokens
- **Higher-order N-grams**: Context window of 3 tokens for better predictions

### 2. **Frequency-based Scoring**
- Tracks token frequencies across the corpus
- Uses statistical analysis to rank suggestions

### 3. **Context-Aware Prediction**
- Analyzes surrounding code context
- Implements sliding window approach
- Combines multiple context levels for accurate predictions

### 4. **Neural-Inspired Scoring Function**
The scoring algorithm combines multiple factors:
```
Score = (Frequency × 40%) + (Context Relevance × 30%) + 
        (Length Penalty × 20%) + (Prefix Matching × 10%)
```

### 5. **TF-IDF Weighting**
- Term Frequency: How often a token appears
- Inverse Document Frequency: Rarity/importance of token
- Balances common patterns with specific context

## 📊 Architecture

```
┌─────────────────────────────────────────┐
│         User Interface (HTML/CSS)        │
│  - Code Editor (Textarea)                │
│  - Suggestions Popup                     │
│  - Training Interface                    │
└────────────────┬────────────────────────┘
                 │
┌────────────────▼────────────────────────┐
│     Application Logic (app.js)          │
│  - Event Handling                        │
│  - UI Updates                            │
│  - Debouncing                            │
│  - Keyboard Navigation                   │
└────────────────┬────────────────────────┘
                 │
┌────────────────▼────────────────────────┐
│      ML Model (ml-model.js)             │
│  ┌────────────────────────────────────┐ │
│  │ Vocabulary Building                 │ │
│  │ - Tokenization                      │ │
│  │ - Frequency Tracking                │ │
│  └────────────────────────────────────┘ │
│  ┌────────────────────────────────────┐ │
│  │ N-gram Models                       │ │
│  │ - Bigram Transitions                │ │
│  │ - Trigram Transitions               │ │
│  │ - Context Windows                   │ │
│  └────────────────────────────────────┘ │
│  ┌────────────────────────────────────┐ │
│  │ Prediction Engine                   │ │
│  │ - Context Analysis                  │ │
│  │ - Score Calculation                 │ │
│  │ - Ranking Algorithm                 │ │
│  └────────────────────────────────────┘ │
└─────────────────────────────────────────┘
```

## 🎓 Training the Model

The model comes pre-trained with JavaScript/TypeScript patterns, but you can improve it:

1. Paste your code samples in the "Model Training" section
2. Click "Train Model"
3. The model will learn from your patterns and improve suggestions

**Training Data Tips**:
- Use real code from your projects
- Include complete functions and classes
- Add comments and documentation
- Mix different coding styles

## 🛠️ Technical Details

### Tokenization
- Preserves code structure (dots, parentheses, brackets)
- Handles multi-character operators
- Case-insensitive for better matching

### Suggestion Generation
1. Extract context (last N tokens)
2. Query trigram model (most specific)
3. Query bigram model (medium specificity)
4. Query vocabulary with prefix matching
5. Combine and score all candidates
6. Rank by confidence score
7. Return top suggestions

### Performance Optimizations
- Input debouncing (150ms)
- Efficient Map/Set data structures
- Lazy evaluation of suggestions
- Cached frequency calculations

## 📦 Files Structure

```
project/
│
├── index.html          # Main HTML structure
├── style.css           # Styling and layout
├── ml-model.js         # ML algorithms and model
├── app.js              # Application logic
└── README.md           # This file
```

## 🌟 Key Features Explained

### Intelligent Suggestions
The model analyzes:
- Previous tokens (context)
- Current partial word (prefix)
- Token frequencies
- Code patterns

### VS Code-style UI
- Dark theme editor
- Floating suggestion popup
- Icon-based type indicators
- Smooth animations

### Real-time Statistics
- Vocabulary size tracking
- Suggestion count display
- Model information panel

## 🔧 Customization

### Add New Keywords
Edit `initializeBaseVocabulary()` in `ml-model.js`:
```javascript
const baseKeywords = [
    // Add your keywords here
    'myCustomKeyword',
    'anotherKeyword'
];
```

### Adjust Context Window
Change in `ml-model.js`:
```javascript
this.contextWindow = 3; // Increase for more context
```

### Modify Scoring Weights
Adjust in `calculateScore()` method:
```javascript
score += freqScore * 40;      // Frequency weight
score += contextScore * 30;    // Context weight
score += lengthPenalty * 20;   // Length weight
score += 10;                   // Prefix bonus
```

## 🎯 Use Cases

- Learning to code with AI assistance
- Rapid prototyping
- Code education and training
- Understanding ML-based text prediction
- Building custom autocomplete systems

## 🤝 Contributing Ideas

Want to enhance this project? Consider:
- Adding syntax highlighting
- Supporting multiple languages (Python, Java, etc.)
- Implementing deep learning models
- Adding code snippet templates
- Creating browser extension version

## 📝 License

Free to use for learning and personal projects!

## 🎉 Enjoy!

Start coding and experience AI-powered autocompletion! The more you use it and train it, the smarter it gets.

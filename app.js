/**
 * Application Logic - Handles UI interaction and autocompletion
 */

class AutocompleteEditor {
    constructor() {
        this.model = new AutocompleteModel();
        this.editor = document.getElementById('codeEditor');
        this.suggestionsPopup = document.getElementById('suggestions');
        this.selectedIndex = 0;
        this.currentSuggestions = [];
        this.debounceTimer = null;
        
        this.initializeEventListeners();
        this.updateStats();
    }
    
    initializeEventListeners() {
        // Editor input event
        this.editor.addEventListener('input', () => {
            clearTimeout(this.debounceTimer);
            this.debounceTimer = setTimeout(() => {
                this.showSuggestions();
            }, 150); // Debounce for performance
        });
        
        // Keyboard navigation
        this.editor.addEventListener('keydown', (e) => {
            if (this.suggestionsPopup.classList.contains('active')) {
                switch(e.key) {
                    case 'ArrowDown':
                        e.preventDefault();
                        this.selectNext();
                        break;
                    case 'ArrowUp':
                        e.preventDefault();
                        this.selectPrevious();
                        break;
                    case 'Tab':
                    case 'Enter':
                        e.preventDefault();
                        this.acceptSuggestion();
                        break;
                    case 'Escape':
                        e.preventDefault();
                        this.hideSuggestions();
                        break;
                }
            } else if (e.key === ' ' && e.ctrlKey) {
                // Ctrl+Space to trigger suggestions
                e.preventDefault();
                this.showSuggestions();
            }
        });
        
        // Click outside to close
        document.addEventListener('click', (e) => {
            if (!this.editor.contains(e.target) && 
                !this.suggestionsPopup.contains(e.target)) {
                this.hideSuggestions();
            }
        });
        
        // Training functionality
        document.getElementById('trainBtn').addEventListener('click', () => {
            this.trainModel();
        });
        
        // Pre-populate with sample code
        this.editor.value = `// Start typing code here!
// Try typing: function, const, class, import, etc.

`;
        this.editor.setSelectionRange(this.editor.value.length, this.editor.value.length);
        this.editor.focus();
    }
    
    showSuggestions() {
        const cursorPosition = this.editor.selectionStart;
        const text = this.editor.value;
        
        // Get suggestions from model
        this.currentSuggestions = this.model.getSuggestions(text, cursorPosition, 8);
        
        if (this.currentSuggestions.length === 0) {
            this.hideSuggestions();
            return;
        }
        
        // Update suggestion count
        document.getElementById('suggestionCount').textContent = this.currentSuggestions.length;
        
        // Render suggestions
        this.renderSuggestions();
        
        // Position popup
        this.positionPopup();
        
        // Show popup
        this.suggestionsPopup.classList.add('active');
        this.selectedIndex = 0;
        this.highlightSelected();
    }
    
    renderSuggestions() {
        const html = this.currentSuggestions.map((suggestion, index) => `
            <div class="suggestion-item" data-index="${index}">
                <span class="suggestion-icon">${this.getIconForType(suggestion.type)}</span>
                <span class="suggestion-text">${this.escapeHtml(suggestion.text)}</span>
                <span class="suggestion-type">${suggestion.type}</span>
            </div>
        `).join('');
        
        this.suggestionsPopup.innerHTML = html;
        
        // Add click handlers
        this.suggestionsPopup.querySelectorAll('.suggestion-item').forEach(item => {
            item.addEventListener('click', () => {
                this.selectedIndex = parseInt(item.dataset.index);
                this.acceptSuggestion();
            });
            
            item.addEventListener('mouseenter', () => {
                this.selectedIndex = parseInt(item.dataset.index);
                this.highlightSelected();
            });
        });
    }
    
    positionPopup() {
        // Get cursor position in textarea
        const textBeforeCursor = this.editor.value.substring(0, this.editor.selectionStart);
        const lines = textBeforeCursor.split('\n');
        const currentLine = lines.length;
        const currentColumn = lines[lines.length - 1].length;
        
        // Approximate positioning (simplified)
        const lineHeight = 25; // Approximate line height
        const charWidth = 9.6; // Approximate character width for monospace
        
        const top = (currentLine - 1) * lineHeight + 30;
        const left = currentColumn * charWidth + 20;
        
        this.suggestionsPopup.style.top = `${top}px`;
        this.suggestionsPopup.style.left = `${left}px`;
    }
    
    hideSuggestions() {
        this.suggestionsPopup.classList.remove('active');
        this.currentSuggestions = [];
        this.selectedIndex = 0;
    }
    
    selectNext() {
        this.selectedIndex = (this.selectedIndex + 1) % this.currentSuggestions.length;
        this.highlightSelected();
    }
    
    selectPrevious() {
        this.selectedIndex = this.selectedIndex - 1;
        if (this.selectedIndex < 0) {
            this.selectedIndex = this.currentSuggestions.length - 1;
        }
        this.highlightSelected();
    }
    
    highlightSelected() {
        const items = this.suggestionsPopup.querySelectorAll('.suggestion-item');
        items.forEach((item, index) => {
            if (index === this.selectedIndex) {
                item.classList.add('selected');
                item.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
            } else {
                item.classList.remove('selected');
            }
        });
    }
    
    acceptSuggestion() {
        if (this.currentSuggestions.length === 0) return;
        
        const suggestion = this.currentSuggestions[this.selectedIndex];
        const cursorPosition = this.editor.selectionStart;
        const text = this.editor.value;
        
        // Find the start of the current word
        let wordStart = cursorPosition;
        while (wordStart > 0 && /[a-zA-Z0-9_.]/.test(text[wordStart - 1])) {
            wordStart--;
        }
        
        // Replace current word with suggestion
        const before = text.substring(0, wordStart);
        const after = text.substring(cursorPosition);
        const newText = before + suggestion.text + after;
        
        this.editor.value = newText;
        
        // Set cursor position after the inserted text
        const newCursorPosition = wordStart + suggestion.text.length;
        this.editor.setSelectionRange(newCursorPosition, newCursorPosition);
        
        this.hideSuggestions();
        this.editor.focus();
    }
    
    trainModel() {
        const trainingData = document.getElementById('trainingData').value;
        const statusDiv = document.getElementById('trainingStatus');
        
        if (!trainingData.trim()) {
            statusDiv.className = 'training-status error';
            statusDiv.textContent = '⚠️ Please provide training data';
            return;
        }
        
        try {
            // Train the model
            this.model.train(trainingData);
            
            // Update stats
            this.updateStats();
            
            // Show success message
            statusDiv.className = 'training-status success';
            statusDiv.textContent = `✓ Model trained successfully! Added ${trainingData.split(/\s+/).length} tokens to vocabulary.`;
            
            // Clear training data
            setTimeout(() => {
                document.getElementById('trainingData').value = '';
                setTimeout(() => {
                    statusDiv.style.display = 'none';
                }, 3000);
            }, 2000);
            
        } catch (error) {
            statusDiv.className = 'training-status error';
            statusDiv.textContent = `⚠️ Training failed: ${error.message}`;
        }
    }
    
    updateStats() {
        document.getElementById('vocabSize').textContent = this.model.getVocabularySize();
        
        // Update embedding info if available
        const embInfo = this.model.getEmbeddingInfo();
        if (embInfo.totalEmbeddings > 0) {
            console.log('📊 Embedding Statistics:');
            console.log(`   - Vector Dimension: ${embInfo.embeddingDim}`);
            console.log(`   - Total Embeddings: ${embInfo.totalEmbeddings}`);
            console.log(`   - Semantic Clusters: ${embInfo.clusters}`);
            console.log(`   - Documents Processed: ${embInfo.totalDocuments}`);
        }
    }
    
    getIconForType(type) {
        const icons = {
            'keyword': '🔑',
            'function': '𝑓',
            'variable': '𝑥',
            'class': '📦',
            'type': '𝑇',
            'property': '•'
        };
        return icons[type] || '○';
    }
    
    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
}

// Initialize the application when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
    const app = new AutocompleteEditor();
    console.log('🤖 AI Autocompletion Editor initialized!');
    console.log('📊 Vocabulary size:', app.model.getVocabularySize());
});

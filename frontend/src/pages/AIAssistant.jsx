import { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';

export default function AIAssistant() {
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content: "Hello! I'm MedClarity AI. Ask me anything about medications, side effects, or finding substitutes.",
      medicines: null
    }
  ]);
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const cleanIngredients = (ingredients) => {
    if (!ingredients || !Array.isArray(ingredients)) return 'N/A';
    return ingredients.map(i => i.replace(/\s*\(\s*$/, '').trim()).join(', ');
  };

  const handleSend = async (e) => {
    e?.preventDefault();
    if (!query.trim()) return;

    const userMessage = { role: 'user', content: query.trim() };
    setMessages((prev) => [...prev, userMessage]);
    setQuery('');
    setIsLoading(true);

    try {
      const response = await fetch('http://localhost:8000/query/text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: userMessage.content }),
      });

      if (!response.ok) {
        throw new Error('Failed to fetch from backend');
      }

      const data = await response.json();
      
      const assistantMessage = {
        role: 'assistant',
        content: data.medicines && data.medicines.length > 0 
          ? data.medicines[0].answer 
          : "I couldn't find detailed information for that query.",
        medicines: data.medicines || [],
        disclaimer: data.disclaimer
      };
      
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (error) {
      console.error(error);
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: 'Sorry, I encountered an error connecting to the backend server. Please make sure the FastAPI server is running on port 8000.',
          error: true,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <main className="pt-16 pb-24 md:pb-8 min-h-screen max-w-7xl mx-auto px-4 md:px-8">
      <div className="flex flex-col h-[calc(100vh-140px)] md:h-[calc(100vh-100px)]">
        {/* Chat History Area */}
        <div className="flex-grow overflow-y-auto py-8 space-y-8 custom-scrollbar">
          {messages.map((msg, index) => (
            <div
              key={index}
              className={`flex ${
                msg.role === 'user' ? 'justify-end' : 'justify-start'
              } animate-in fade-in duration-500`}
            >
              {msg.role === 'user' ? (
                <div className="max-w-[85%] md:max-w-[75%] bg-primary-container text-white p-4 rounded-2xl rounded-tr-none shadow-soft">
                  <p className="font-body-md whitespace-pre-wrap">{msg.content}</p>
                </div>
              ) : (
                <div className="max-w-[95%] md:max-w-[90%] space-y-4">
                  <div className="flex items-center gap-2 mb-2">
                    <div className="w-8 h-8 bg-blue-700 rounded-full flex items-center justify-center text-white">
                      <span className="material-symbols-outlined text-sm">smart_toy</span>
                    </div>
                    <span className="font-label-md text-blue-700">MedClarity Assistant</span>
                    {!msg.error && index > 0 && (
                      <span className="flex items-center gap-1 bg-secondary-container text-on-secondary-container px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider">
                        <span className="material-symbols-outlined text-[12px]" style={{ fontVariationSettings: "'FILL' 1" }}>
                          verified
                        </span>
                        Verified Clinical Data
                      </span>
                    )}
                  </div>
                  <div className={`bg-white border ${msg.error ? 'border-red-200' : 'border-slate-200'} rounded-2xl p-6 shadow-soft space-y-6`}>
                    <section className="space-y-3 prose prose-slate prose-p:font-body-md prose-p:text-on-surface-variant prose-p:leading-relaxed prose-li:font-body-md prose-li:text-on-surface-variant prose-strong:font-semibold max-w-none">
                      <ReactMarkdown>{msg.content}</ReactMarkdown>
                    </section>

                    {/* Display Medicines Info if Available */}
                    {msg.medicines && msg.medicines.length > 0 && msg.medicines.map((med, i) => (
                      <div key={i} className="space-y-6">
                        <div className="bg-surface-container-low border-l-4 border-primary px-4 py-4 rounded-r-lg">
                          <div className="flex items-start gap-3">
                            <span className="material-symbols-outlined text-primary mt-1">info</span>
                            <div className="space-y-1">
                              <p className="font-label-md text-primary">Details for {med.medicine_name}</p>
                              <p className="font-body-sm text-on-surface-variant">
                                <strong>Active Ingredients:</strong> {cleanIngredients(med.active_ingredients)}<br/>
                                <strong>Dosage Form:</strong> {med.dosage_forms?.join(', ')}<br/>
                                <strong>Class:</strong> {med.drug_class}
                              </p>
                            </div>
                          </div>
                        </div>

                        {med.substitutes && med.substitutes.length > 0 && (
                          <div>
                            <h4 className="font-label-md text-on-background mb-3">Top Substitutes</h4>
                            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                              {med.substitutes.slice(0, 6).map((sub, j) => (
                                <div key={j} className="p-4 border border-slate-100 bg-slate-50 rounded-xl hover:border-blue-200 transition-colors">
                                  <div className="flex justify-between items-start mb-2">
                                    <span className="font-label-md text-on-background">{sub.name}</span>
                                    <span className="text-xs bg-white px-2 py-1 rounded-full text-slate-500 border border-slate-200">
                                      Match: {(sub.similarity_score * 100).toFixed(0)}%
                                    </span>
                                  </div>
                                  <p className="font-body-sm text-on-surface-variant">By {sub.manufacturer}</p>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    ))}
                    
                    {msg.disclaimer && (
                      <p className="text-xs text-slate-400 border-t border-slate-100 pt-3">
                        {msg.disclaimer}
                      </p>
                    )}
                  </div>
                </div>
              )}
            </div>
          ))}
          {isLoading && (
            <div className="flex justify-start animate-in fade-in duration-500">
               <div className="max-w-[95%] md:max-w-[90%] space-y-4">
                <div className="flex items-center gap-2 mb-2">
                  <div className="w-8 h-8 bg-blue-700 rounded-full flex items-center justify-center text-white animate-pulse">
                    <span className="material-symbols-outlined text-sm">smart_toy</span>
                  </div>
                  <span className="font-label-md text-blue-700 animate-pulse">MedClarity Assistant is thinking...</span>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {/* Input Area */}
        <div className="mt-auto pt-4 bg-background">
          <form onSubmit={handleSend} className="relative max-w-6xl mx-auto group">
            <div className="absolute inset-y-0 left-5 flex items-center pointer-events-none">
              <span className="material-symbols-outlined text-slate-400 group-focus-within:text-blue-700 transition-colors text-2xl">
                smart_toy
              </span>
            </div>
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              disabled={isLoading}
              className="w-full bg-white border border-slate-200 rounded-2xl py-6 pl-14 pr-20 focus:outline-none focus:ring-2 focus:ring-blue-700/10 focus:border-blue-700 shadow-soft transition-all text-base text-on-surface disabled:opacity-70"
              placeholder="Ask MedClarity anything about medications..."
              type="text"
            />
            <div className="absolute inset-y-0 right-3 flex items-center">
              <button type="submit" disabled={isLoading || !query.trim()} className="bg-blue-700 text-white p-3 rounded-xl hover:bg-blue-800 transition-all active:scale-95 shadow-lg shadow-blue-700/20 disabled:opacity-50 flex items-center justify-center">
                <span className="material-symbols-outlined text-[20px]">send</span>
              </button>
            </div>
          </form>
          <p className="text-center text-[10px] text-slate-400 mt-4 px-4">
            MedClarity AI provides information for educational purposes only. Always consult a healthcare professional.
          </p>
        </div>
      </div>

      
      {/* Sidebar Widget for Desktop */}
      <aside className="hidden xl:block fixed right-8 top-24 w-64 space-y-6">
        <div className="bg-white rounded-2xl p-5 shadow-soft border border-slate-100">
          <h4 className="font-label-md text-on-background mb-4">Quick Questions</h4>
          <div className="space-y-3">
            <button onClick={() => setQuery("What are the side effects of Dolo 650?")} className="w-full text-left font-body-sm text-slate-600 hover:text-blue-700 transition-colors line-clamp-1">Side effects of Dolo 650?</button>
            <button onClick={() => setQuery("Substitutes for Crocin Advance")} className="w-full text-left font-body-sm text-slate-600 hover:text-blue-700 transition-colors line-clamp-1">Substitutes for Crocin</button>
            <button onClick={() => setQuery("Is paracetamol safe for kids?")} className="w-full text-left font-body-sm text-slate-600 hover:text-blue-700 transition-colors line-clamp-1">Safe for kids?</button>
          </div>
        </div>
      </aside>

      {/* Chatbot FAB */}
      <button 
        onClick={() => document.querySelector('input[type="text"]').focus()}
        className="fixed bottom-24 right-6 md:bottom-10 md:right-10 w-14 h-14 bg-blue-700 text-white rounded-full shadow-lg flex items-center justify-center active:scale-95 transition-all z-40 hover:bg-blue-800 hover:shadow-xl group"
      >
        <span className="material-symbols-outlined group-hover:scale-110 transition-transform duration-300" style={{ fontVariationSettings: "'FILL' 1" }}>smart_toy</span>
      </button>
    </main>
  );
}

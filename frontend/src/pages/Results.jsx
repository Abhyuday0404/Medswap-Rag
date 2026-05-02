import { useSearchParams } from 'react-router-dom';
import { useState, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';

export default function Results() {
  const [searchParams] = useSearchParams();
  const q = searchParams.get('q');
  
  const [data, setData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const cleanIngredients = (ingredients) => {
    if (!ingredients || !Array.isArray(ingredients)) return 'N/A';
    // Remove trailing open parenthesis and trim
    return ingredients.map(i => i.replace(/\s*\(\s*$/, '').trim()).join(', ');
  };

  useEffect(() => {
    if (!q) return;
    
    const fetchData = async () => {
      setIsLoading(true);
      setError(null);
      try {
        const response = await fetch('http://localhost:8000/query/text', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: q })
        });
        if (!response.ok) throw new Error('Failed to fetch from backend');
        const resData = await response.json();
        setData(resData);
      } catch (err) {
        setError(err.message);
      } finally {
        setIsLoading(false);
      }
    };
    
    fetchData();
  }, [q]);

  return (
    <main className="max-w-7xl mx-auto px-4 md:px-8 pt-24 pb-32">
      <div className="flex flex-col md:flex-row gap-8">
        {/* Sidebar Filters */}
        <aside className="w-full md:w-64 flex-shrink-0 space-y-6">
          <div className="bg-orange-50 border-l-4 border-orange-500 p-6 rounded-xl shadow-sm">
            <div className="flex items-center gap-2 mb-3 text-orange-800">
              <span className="material-symbols-outlined text-2xl" style={{ fontVariationSettings: "'FILL' 1" }}>warning</span>
              <h3 className="font-headline-md text-base font-bold uppercase tracking-wide">Medical Disclaimer</h3>
            </div>
            <p className="font-body-sm text-orange-900 leading-relaxed"><span className="font-semibold">Please consult a doctor before taking any medication.</span> {data?.disclaimer}</p>
          </div>
        </aside>

        {/* Results Content */}
        <div className="flex-1 space-y-8">
          <div className="flex items-center justify-between">
            <p className="font-body-md text-slate-600">
              Showing results for <span className="font-bold text-on-surface">'{q}'</span>
            </p>
          </div>

          {isLoading && (
            <div className="flex justify-center items-center py-20">
              <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary"></div>
            </div>
          )}
          {error && (
            <div className="bg-red-50 text-red-600 p-6 rounded-xl border border-red-200">
              <p>Error: {error}</p>
            </div>
          )}

          {data && data.medicines && (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
              {data.medicines.flatMap((med) => {
                const cards = [{
                  name: med.medicine_name,
                  found_in_db: med.found_in_db,
                  drug_class: med.drug_class,
                  dosage_forms: med.dosage_forms,
                  active_ingredients: med.active_ingredients
                }];
                
                const CATEGORIES = ["Fever", "Headache", "Cold & Cough", "Acidity", "Body Ache", "Allergy"];
                const isCategory = CATEGORIES.includes(q);
                
                // If the user clicked a category expand related hits into main cards
                if (isCategory && med.substitutes && med.substitutes.length > 0) {
                  med.substitutes.slice(0, 5).forEach(sub => {
                    cards.push({
                      name: sub.name,
                      found_in_db: true,
                      drug_class: med.drug_class || 'Various',
                      dosage_forms: sub.dosage_forms,
                      active_ingredients: sub.active_ingredients
                    });
                  });
                }
                
                return cards;
              }).map((item, index) => (
                <div key={index} className="bg-white rounded-2xl p-6 shadow-soft border border-slate-100 flex flex-col justify-between hover:shadow-focus transition-all duration-300">
                  <div>
                    <div className="flex justify-between items-start mb-4">
                      <div className="space-y-1">
                        <div className="flex items-center gap-2">
                          <h3 className="font-headline-md text-headline-md text-on-surface">{item.name}</h3>
                          {item.found_in_db && (
                            <span className="flex items-center gap-1 bg-secondary-container/30 text-on-secondary-container px-2 py-0.5 rounded-full text-[10px] font-bold">
                              <span className="material-symbols-outlined text-[14px]" style={{ fontVariationSettings: "'FILL' 1" }}>verified</span>
                              VERIFIED
                            </span>
                          )}
                        </div>
                        <p className="font-label-sm text-label-sm text-slate-500">{item.drug_class}</p>
                      </div>
                      <div className="text-right">
                        <p className="font-label-sm text-slate-400">{item.dosage_forms?.join(', ')}</p>
                      </div>
                    </div>
                    <div className="bg-surface-container-low rounded-xl p-4 mb-6">
                      <p className="font-label-sm text-slate-500 mb-1">Normalized Ingredients</p>
                      <p className="font-body-md font-semibold text-primary-container">{cleanIngredients(item.active_ingredients)}</p>
                    </div>
                  </div>
                  <div className="flex gap-3">
                    <button className="flex-1 py-2.5 px-4 bg-primary text-white rounded-lg font-label-md active:scale-[0.98] transition-transform">
                      View Details
                    </button>
                    <button className="flex-1 py-2.5 px-4 border border-primary text-primary rounded-lg font-label-md hover:bg-primary-container/5 transition-colors">
                      Substitutes
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
      
      {/* FAB */}
      <button className="fixed bottom-24 right-6 md:bottom-10 md:right-10 w-14 h-14 bg-primary-container text-white rounded-full shadow-lg flex items-center justify-center active:scale-95 transition-transform z-40 hover:bg-primary">
        <span className="material-symbols-outlined" style={{ fontVariationSettings: "'FILL' 1" }}>smart_toy</span>
      </button>
    </main>
  );
}

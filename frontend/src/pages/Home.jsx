import { useState } from 'react';
import { useNavigate } from 'react-router-dom';

export default function Home() {
  const navigate = useNavigate();
  const [query, setQuery] = useState('');

  const handleSearch = (e) => {
    e.preventDefault();
    if (query.trim()) {
      navigate(`/results?q=${encodeURIComponent(query)}`);
    }
  };

  return (
    <main className="pt-24 pb-32 max-w-7xl mx-auto px-4 md:px-8">
      {/* Hero Search Section */}
      <section className="flex flex-col items-center text-center mb-20 py-12">
        <h1 className="font-headline-xl text-headline-xl text-on-surface mb-4">Clinical Clarity for your health.</h1>
        <p className="font-body-lg text-body-lg text-slate-600 max-w-2xl mb-10">Search medical literature, conditions, and treatments with AI-verified precision.</p>
        
        {/* Search Bar Component */}
        <form onSubmit={handleSearch} className="w-full max-w-3xl relative group">
          <div className="absolute inset-y-0 left-6 flex items-center pointer-events-none">
            <span className="material-symbols-outlined text-primary text-2xl">search</span>
          </div>
          <input 
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="w-full h-16 pl-16 pr-6 rounded-full border border-outline-variant bg-white shadow-soft focus:ring-4 focus:ring-primary/10 focus:border-primary transition-all text-body-md outline-none" 
            placeholder="Search Particular Medicines...." 
            type="text"
            required
          />
          <button type="submit" className="absolute right-3 top-3 bottom-3 bg-primary text-on-primary px-8 rounded-full font-label-md hover:opacity-90 active:scale-95 transition-all">
            Search
          </button>
        </form>
      </section>

      {/* Browse by Category Section */}
      <section>
        <div className="flex items-center justify-between mb-8">
          <h2 className="font-headline-md text-headline-md">Browse by Category</h2>
          <button className="text-primary font-label-md flex items-center hover:underline">
            View All <span className="material-symbols-outlined text-sm ml-1">chevron_right</span>
          </button>
        </div>
        
        {/* Category Chips Grid */}
        <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-4">
          {[
            { icon: "thermostat", label: "Fever" },
            { icon: "psychology", label: "Headache" },
            { icon: "severe_cold", label: "Cold & Cough" },
            { icon: "local_fire_department", label: "Acidity" },
            { icon: "personal_injury", label: "Body Ache" },
            { icon: "masks", label: "Allergy" }
          ].map((cat) => (
            <div key={cat.label} className="bg-white border border-slate-100 p-6 rounded-xl text-center hover:shadow-soft transition-all cursor-pointer group" onClick={() => navigate(`/results?q=${encodeURIComponent(cat.label)}`)}>
              <div className="w-12 h-12 bg-blue-50 rounded-full flex items-center justify-center mx-auto mb-4 group-hover:bg-primary transition-colors">
                <span className="material-symbols-outlined text-primary group-hover:text-white">{cat.icon}</span>
              </div>
              <span className="font-label-md text-on-surface">{cat.label}</span>
            </div>
          ))}
        </div>
      </section>

      {/* Informational Callout */}
      <div className="mt-20 p-8 bg-blue-50 border-l-4 border-primary rounded-r-xl">
        <div className="flex items-start space-x-4">
          <span className="material-symbols-outlined text-primary" style={{fontVariationSettings: "'FILL' 1"}}>verified_user</span>
          <div>
            <h3 className="font-label-md text-primary mb-2">Medical Disclaimer & Accuracy</h3>
            <p className="font-body-sm text-slate-700">All information provided by MedClarity AI is sourced from institutional databases and peer-reviewed medical journals. This tool is intended for informational purposes only and does not constitute medical advice, diagnosis, or treatment.</p>
          </div>
        </div>
      </div>

      {/* Chatbot FAB */}
      <button 
        onClick={() => navigate('/assistant')}
        className="fixed bottom-24 right-6 md:bottom-10 md:right-10 w-14 h-14 bg-blue-700 text-white rounded-full shadow-lg flex items-center justify-center active:scale-95 transition-all z-40 hover:bg-blue-800 hover:shadow-xl group"
      >
        <span className="material-symbols-outlined group-hover:scale-110 transition-transform duration-300" style={{ fontVariationSettings: "'FILL' 1" }}>smart_toy</span>
      </button>
    </main>
  );
}

import { Link, useLocation } from 'react-router-dom';

export default function Header() {
  const location = useLocation();
  const isResultsPage = location.pathname === '/results';
  const isHomePage = location.pathname === '/home';
  const isAssistantPage = location.pathname === '/assistant';

  const activeClass = "text-blue-700 dark:text-blue-400 font-semibold border-b-2 border-blue-700 px-3 py-2";
  const inactiveClass = "text-slate-600 dark:text-slate-400 font-medium hover:bg-slate-50 dark:hover:bg-slate-900 transition-colors px-3 py-2 rounded-lg";

  return (
    <header className="bg-white dark:bg-slate-950 fixed top-0 w-full z-50 border-b border-slate-200 dark:border-slate-800 shadow-[0_4px_20px_rgba(0,0,0,0.05)] font-public-sans antialiased">
      <div className="flex justify-between items-center h-16 px-4 md:px-8 max-w-7xl mx-auto">
        <Link to="/" className="text-xl font-bold tracking-tight text-blue-700 dark:text-blue-500">
          MedClarity AI
        </Link>
        
        {isResultsPage ? (
          <form 
            onSubmit={(e) => {
              e.preventDefault();
              const q = e.target.search.value;
              if(q.trim()) window.location.href = `/results?q=${encodeURIComponent(q)}`;
            }} 
            className="hidden md:flex flex-1 max-w-xl mx-8"
          >
            <div className="relative w-full">
              <span className="material-symbols-outlined absolute left-3 top-1/2 -translate-y-1/2 text-slate-400">search</span>
              <input 
                name="search"
                className="w-full pl-10 pr-4 py-2 bg-surface-container-low border-none rounded-full text-body-md focus:ring-2 focus:ring-primary-container outline-none" 
                placeholder="Search medicines..." 
                type="text" 
                defaultValue={new URLSearchParams(location.search).get('q') || ''}
              />
            </div>
          </form>
        ) : (
          <nav className="hidden md:flex items-center space-x-8">
            <Link to="/home" className={isHomePage ? activeClass : inactiveClass}>
              Home
            </Link>
            <Link to="/assistant" className={isAssistantPage ? activeClass : inactiveClass}>
              AI Assistant
            </Link>
          </nav>
        )}

        <div className="flex items-center space-x-4">
          <button className="p-2 text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-900 transition-colors rounded-full active:opacity-80">
            <span className="material-symbols-outlined">history</span>
          </button>
          <button className="p-2 text-slate-600 dark:text-slate-400 hover:bg-slate-50 dark:hover:bg-slate-900 transition-colors rounded-full active:opacity-80">
            <span className="material-symbols-outlined">account_circle</span>
          </button>
        </div>
      </div>
    </header>
  );
}

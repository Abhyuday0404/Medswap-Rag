import { Link, useLocation } from 'react-router-dom';

export default function BottomNav() {
  const location = useLocation();
  const isHomePage = location.pathname === '/home';
  const isAssistantPage = location.pathname === '/assistant';

  return (
    <nav className={`fixed bottom-0 left-0 w-full flex justify-around items-center h-20 px-2 pb-safe bg-white/95 dark:bg-slate-900/95 backdrop-blur-md z-50 border-t border-slate-100 dark:border-slate-800 shadow-[0_-4px_15px_rgba(0,0,0,0.03)] md:hidden`}>
      <Link className={`flex flex-col items-center justify-center rounded-xl px-4 py-1.5 transition-transform duration-150 active:scale-95 ${isHomePage ? 'bg-blue-50 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300' : 'text-slate-500 dark:text-slate-400 hover:text-blue-600 dark:hover:text-blue-400'}`} to="/home">
        <span className="material-symbols-outlined">home</span>
        <span className="font-public-sans text-[11px] font-medium mt-1">Home</span>
      </Link>
      <Link className={`flex flex-col items-center justify-center rounded-xl px-4 py-1.5 transition-transform duration-150 active:scale-95 ${isAssistantPage ? 'bg-blue-50 dark:bg-blue-900/30 text-blue-700 dark:text-blue-300' : 'text-slate-500 dark:text-slate-400 hover:text-blue-600 dark:hover:text-blue-400'}`} to="/assistant">
        <span className="material-symbols-outlined">smart_toy</span>
        <span className="font-public-sans text-[11px] font-medium mt-1">AI Assistant</span>
      </Link>
    </nav>
  );
}

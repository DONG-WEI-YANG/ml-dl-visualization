import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { lazy, Suspense, useState } from "react";
import ErrorBoundary from "./components/ErrorBoundary";
import { AuthProvider, useAuth } from "./hooks/useAuth";
import Layout from "./components/Layout";
import Home from "./pages/Home";
import Login from "./pages/Login";
import NotFound from "./pages/NotFound";
import CloudLoadingState from "./components/CloudLoadingState";
import ChangePasswordDialog from "./components/auth/ChangePasswordDialog";

const WeekPage = lazy(() => import("./pages/WeekPage"));
const Dashboard = lazy(() => import("./pages/Dashboard"));
const AdminSettings = lazy(() => import("./pages/AdminSettings"));
const UserManagement = lazy(() => import("./pages/UserManagement"));
const QuizManagement = lazy(() => import("./pages/QuizManagement"));
const AuditLog = lazy(() => import("./pages/AuditLog"));
const SurveyPage = lazy(() => import("./pages/SurveyPage"));

function RouteFallback() {
  return <div className="p-8 text-center text-sm text-gray-500" role="status">載入頁面中…</div>;
}

function ForcedPasswordGate() {
  const { user } = useAuth();
  if (!user?.must_change_password) return null;
  return <ChangePasswordDialog forced onClose={() => {}} />;
}

function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user, loading, verification, cloudStatus, retryVerification, logout } = useAuth();
  const [offlineEntry, setOfflineEntry] = useState(false);
  if (loading && !offlineEntry) {
    return <CloudLoadingState phase={cloudStatus === "waking" ? "waking" : "connecting"} onEnterOffline={() => setOfflineEntry(true)} onRetry={() => void retryVerification()} onLogout={logout} />;
  }
  if (verification === "unverified" && !offlineEntry) return <CloudLoadingState phase="unavailable" onEnterOffline={() => setOfflineEntry(true)} onRetry={() => void retryVerification()} onLogout={logout} />;
  if (offlineEntry || verification === "unverified") return <>{children}</>;
  if (!user) return <Navigate to="/login" replace />;
  if (user.must_change_password) return <ForcedPasswordGate />;
  return <>{children}</>;
}

function RequireVerified({ children }: { children: React.ReactNode }) {
  const { user, verification } = useAuth();
  if (!user || verification !== "authenticated") return <Navigate to="/" replace />;
  return <>{children}</>;
}

export default function App() {
  return (
    <ErrorBoundary>
      <AuthProvider>
        <BrowserRouter basename={import.meta.env.BASE_URL}>
          <Suspense fallback={<RouteFallback />}>
          <Routes>
            <Route path="/login" element={<Login />} />
            <Route
              path="/"
              element={
                <RequireAuth>
                  <Layout />
                </RequireAuth>
              }
            >
              <Route index element={<Home />} />
              <Route path="week/:weekId" element={<WeekPage />} />
              <Route path="dashboard" element={<RequireVerified><Dashboard /></RequireVerified>} />
              <Route path="survey" element={<RequireVerified><SurveyPage /></RequireVerified>} />
              <Route path="admin" element={<RequireVerified><AdminSettings /></RequireVerified>} />
              <Route path="admin/users" element={<RequireVerified><UserManagement /></RequireVerified>} />
              <Route path="admin/quiz" element={<RequireVerified><QuizManagement /></RequireVerified>} />
              <Route path="admin/audit" element={<RequireVerified><AuditLog /></RequireVerified>} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
          </Suspense>
        </BrowserRouter>
      </AuthProvider>
    </ErrorBoundary>
  );
}

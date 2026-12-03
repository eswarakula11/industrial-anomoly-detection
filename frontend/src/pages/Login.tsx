import { useState } from "react";
import { FirebaseError } from "firebase/app";
import { Loader2, LogIn } from "lucide-react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/Button";
import { useAuth } from "@/contexts/AuthContext";

interface LoginLocationState {
  from?: {
    pathname?: string;
    search?: string;
    hash?: string;
  };
}

function getSignInError(error: unknown): string {
  if (error instanceof FirebaseError) {
    if (error.code === "auth/unauthorized-domain") {
      return "Add this site's host (localhost or 127.0.0.1) to Firebase Authentication's authorized domains.";
    }
    if (error.code === "auth/operation-not-allowed") {
      return "Enable Google as a sign-in provider in Firebase Authentication.";
    }
    if (error.code === "auth/popup-blocked") {
      return "Your browser blocked the Google sign-in popup. Allow popups and try again.";
    }
  }
  return error instanceof Error ? error.message : "Google sign-in failed. Please try again.";
}

export default function Login() {
  const { user, loading, authError, signInWithGoogle } = useAuth();
  const [signingIn, setSigningIn] = useState(false);
  const [error, setError] = useState("");
  const location = useLocation();
  const navigate = useNavigate();
  const from = (location.state as LoginLocationState | null)?.from;

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-industrial-dark text-slate-300">
        <Loader2 className="mr-2 h-5 w-5 animate-spin" />
        Checking sign-in...
      </div>
    );
  }

  if (user) return <Navigate to="/" replace />;

  const handleSignIn = async () => {
    setSigningIn(true);
    setError("");
    try {
      await signInWithGoogle();
      navigate(`${from?.pathname ?? "/"}${from?.search ?? ""}${from?.hash ?? ""}`, { replace: true });
    } catch (reason) {
      setError(getSignInError(reason));
    } finally {
      setSigningIn(false);
    }
  };

  return (
    <main className="flex min-h-screen items-center justify-center bg-industrial-dark px-4 py-10">
      <section className="w-full max-w-md rounded-xl border border-industrial-border bg-industrial-panel p-8 shadow-xl">
        <div className="mb-7 text-center">
          <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-industrial-accent/20 text-industrial-accent">
            <LogIn className="h-6 w-6" />
          </div>
          <h1 className="text-xl font-semibold text-white">Industrial AI</h1>
          <p className="mt-2 text-sm text-slate-400">Sign in to continue to your workspace.</p>
        </div>

        <Button
          className="flex w-full items-center justify-center gap-2"
          size="lg"
          onClick={handleSignIn}
          disabled={signingIn}
        >
          {signingIn
            ? <><Loader2 className="h-4 w-4 animate-spin" />Signing in...</>
            : <><span aria-hidden="true" className="font-bold">G</span>Continue with Google</>}
        </Button>

        {(error || authError) && (
          <p role="alert" className="mt-4 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-300">
            {error || authError}
          </p>
        )}

        <p className="mt-6 text-center text-xs text-slate-500">
          Sign-in is secured by Firebase Authentication.
        </p>
      </section>
    </main>
  );
}

import { getApp, getApps, initializeApp } from "firebase/app";
import { getAuth } from "firebase/auth";

const firebaseConfig = {
  apiKey: "AIzaSyCy5XQFPmkol4maGsMhJjBBWo6AWwLAG7I",
  authDomain: "industrial-anomoly-detection.firebaseapp.com",
  projectId: "industrial-anomoly-detection",
  storageBucket: "industrial-anomoly-detection.firebasestorage.app",
  messagingSenderId: "1063847023587",
  appId: "1:1063847023587:web:fe6b3a2fa81a0369fc46d6",
};

const firebaseApp = getApps().length ? getApp() : initializeApp(firebaseConfig);

export const auth = getAuth(firebaseApp);

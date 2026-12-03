import { useEffect, useState } from "react";
import type { ImgHTMLAttributes } from "react";
import { auth } from "@/lib/firebase";

interface Props extends Omit<ImgHTMLAttributes<HTMLImageElement>, "src"> {
  src?: string | null;
}

export function ProtectedImage({ src, alt, className, ...imageProps }: Props) {
  const [objectUrl, setObjectUrl] = useState("");
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    let active = true;
    let createdUrl = "";
    setObjectUrl("");
    setLoadError("");

    if (!src) {
      setLoadError("Image is unavailable.");
      return () => { active = false; };
    }

    const loadImage = async () => {
      const user = auth.currentUser;
      if (!user) throw new Error("Sign in is required to view this image.");
      const token = await user.getIdToken();
      const response = await fetch(src, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!response.ok) {
        throw new Error(`Image request failed with status ${response.status}.`);
      }
      createdUrl = URL.createObjectURL(await response.blob());
      if (active) setObjectUrl(createdUrl);
    };

    void loadImage().catch((error: unknown) => {
      if (active) {
        setLoadError(error instanceof Error ? error.message : "Image could not be loaded.");
      }
    });

    return () => {
      active = false;
      if (createdUrl) URL.revokeObjectURL(createdUrl);
    };
  }, [src]);

  if (loadError) {
    return <div role="img" aria-label={alt} className={className}>{loadError}</div>;
  }
  if (!objectUrl) {
    return <div role="status" aria-label={`Loading ${alt}`} className={className}>Loading image...</div>;
  }

  return <img src={objectUrl} alt={alt} className={className} {...imageProps} />;
}

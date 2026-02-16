import React from 'react';
import Button from './ui/Button';
import Card from './ui/Card';
import { AlertTriangle, CheckCircle } from 'lucide-react';

const QualityCheck = ({ issues, onEnhance, onProceed, onUploadNew }) => {
  const hasIssues = issues && issues.length > 0;

  return (
    <div className="max-w-2xl mx-auto space-y-6">
      <div className="text-center">
        <h2 className="text-2xl font-bold text-gray-900">Image Quality Check</h2>
        <p className="text-gray-500">We analyze your image for B2B catalog standards.</p>
      </div>

      <Card className="border-t-4 border-t-blue-500">
        <div className="flex flex-col items-center space-y-4 py-4">
          {hasIssues ? (
            <div className="bg-yellow-100 p-4 rounded-full text-yellow-600">
              <AlertTriangle size={48} />
            </div>
          ) : (
            <div className="bg-green-100 p-4 rounded-full text-green-600">
              <CheckCircle size={48} />
            </div>
          )}

          <h3 className="text-xl font-semibold">
            {hasIssues ? "Issues Detected" : "Quality Check Passed!"}
          </h3>

          {hasIssues && (
            <div className="w-full bg-yellow-50 border border-yellow-200 rounded-lg p-4">
              <p className="text-sm text-yellow-800 font-medium mb-2">The AI found the following potential issues:</p>
              <ul className="list-disc list-inside space-y-1 text-sm text-yellow-700">
                {issues.map((issue, idx) => (
                  <li key={idx} className="capitalize">{issue.replace(/_/g, ' ')}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="text-center max-w-md text-gray-600">
            {hasIssues
              ? "We recommend enhancing the image with AI to remove distractions and improve clarity."
              : "Your image meets our quality standards. You can proceed directly."}
          </div>
        </div>

        <div className="flex flex-col sm:flex-row gap-4 justify-center mt-6 pt-6 border-t border-gray-100">
          {hasIssues ? (
            <>
              <Button onClick={onEnhance} className="w-full sm:w-auto">
                ✨ Fix with AI
              </Button>
              <Button variant="secondary" onClick={onProceed} className="w-full sm:w-auto">
                Proceed Anyway
              </Button>
            </>
          ) : (
            <Button onClick={onProceed} className="w-full sm:w-auto">
              Continue
            </Button>
          )}
           <Button variant="ghost" onClick={onUploadNew} className="w-full sm:w-auto text-sm">
             Upload Different Image
           </Button>
        </div>
      </Card>
    </div>
  );
};

export default QualityCheck;
